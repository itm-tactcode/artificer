# Tests for scripts/ci-check-windows-paths.ps1. Run with: pwsh -File scripts/tests/ci-check-windows-paths.tests.ps1
# Builds sample files in a temporary folder, runs the check on each, and compares exit codes.
# Exit 0 when every case behaves as expected, 1 otherwise.
$ErrorActionPreference = "Stop"
$checker = Join-Path (Split-Path -Parent $PSScriptRoot) "ci-check-windows-paths.ps1"
$pwshPath = [System.Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
$root = Join-Path ([System.IO.Path]::GetTempPath()) ("artificer-path-check-tests-" + [guid]::NewGuid().ToString("N"))
[void][System.IO.Directory]::CreateDirectory($root)
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.Formats.Tar

$B = [string][char]92
$script:passed = 0
$script:failedCases = New-Object System.Collections.Generic.List[string]
$script:n = 0

function Invoke-Check([string]$script, [string[]]$paths, [hashtable]$envVars) {
  $saved = [Environment]::GetEnvironmentVariable("USERPROFILE")
  [Environment]::SetEnvironmentVariable("USERPROFILE", $null)
  if ($envVars) { foreach ($k in $envVars.Keys) { [Environment]::SetEnvironmentVariable($k, $envVars[$k]) } }
  try {
    $out = & $pwshPath -NoProfile -File $script @paths 2>&1 | Out-String
    return @($LASTEXITCODE, $out)
  } finally {
    [Environment]::SetEnvironmentVariable("USERPROFILE", $saved)
  }
}

function New-Sample([byte[]]$bytes, [string]$ext = ".bin") {
  $script:n++
  $p = Join-Path $root ("sample" + $script:n + $ext)
  [System.IO.File]::WriteAllBytes($p, $bytes)
  return $p
}

function Assert-Exit([string]$name, [int]$want, [string]$script, [string[]]$paths, [hashtable]$envVars = $null, [string]$message = $null) {
  $r = Invoke-Check $script $paths $envVars
  $ok = ($r[0] -eq $want)
  if ($ok -and $message) { $ok = $r[1].Contains($message) }
  if ($ok) { $script:passed++ } else { $script:failedCases.Add("$name (exit $($r[0]), expected $want)") }
}

function Get-Encoded([string]$text, [string]$kind) {
  switch ($kind) {
    "ascii" { return [byte[]](@(0, 1, 32) + [System.Text.Encoding]::UTF8.GetBytes($text) + [System.Text.Encoding]::ASCII.GetBytes(" end")) }
    "le" { return [byte[]](@(0, 1) + [System.Text.Encoding]::Unicode.GetBytes($text) + @(0, 0)) }
    "le-odd" { return [byte[]](@(0, 1, 2) + [System.Text.Encoding]::Unicode.GetBytes($text) + @(0, 0)) }
    "be" { return [byte[]](@(0, 1) + [System.Text.Encoding]::BigEndianUnicode.GetBytes($text)) }
    "be-odd" { return [byte[]](@(0, 1, 2) + [System.Text.Encoding]::BigEndianUnicode.GetBytes($text)) }
  }
}

function New-ZipBytes([object[]]$entries, [System.IO.Compression.CompressionLevel]$level = [System.IO.Compression.CompressionLevel]::Optimal) {
  $ms = New-Object System.IO.MemoryStream
  $zip = [System.IO.Compression.ZipArchive]::new($ms, [System.IO.Compression.ZipArchiveMode]::Create, $true)
  foreach ($e in $entries) {
    $entry = $zip.CreateEntry($e[0], $level)
    $s = $entry.Open()
    $data = [byte[]]$e[1]
    $s.Write($data, 0, $data.Length)
    $s.Dispose()
  }
  $zip.Dispose()
  return ,$ms.ToArray()
}

function New-GzipBytes([byte[]]$data) {
  $ms = New-Object System.IO.MemoryStream
  $gz = [System.IO.Compression.GZipStream]::new($ms, [System.IO.Compression.CompressionLevel]::Optimal, $true)
  $gz.Write($data, 0, $data.Length)
  $gz.Dispose()
  return ,$ms.ToArray()
}

function Join-Bytes([byte[]]$first, [byte[]]$second) {
  $all = New-Object byte[] ($first.Length + $second.Length)
  [Array]::Copy($first, 0, $all, 0, $first.Length)
  [Array]::Copy($second, 0, $all, $first.Length, $second.Length)
  return ,$all
}

function New-TarBytes([object[]]$entries) {
  $ms = New-Object System.IO.MemoryStream
  $tw = [System.Formats.Tar.TarWriter]::new($ms, [System.Formats.Tar.TarEntryFormat]::Ustar, $true)
  foreach ($e in $entries) {
    $entry = [System.Formats.Tar.UstarTarEntry]::new([System.Formats.Tar.TarEntryType]::RegularFile, $e[0])
    $data = [byte[]]$e[1]
    $entry.DataStream = [System.IO.MemoryStream]::new($data)
    $tw.WriteEntry($entry)
  }
  $tw.Dispose()
  return ,$ms.ToArray()
}

# ZipCrypto-encrypted stored zip with one entry, written by hand.
function New-ZipCryptoZip([string]$name, [byte[]]$data, [string]$password) {
  $crcTable = New-Object 'uint32[]' 256
  for ($i = 0; $i -lt 256; $i++) {
    [uint32]$x = $i
    for ($k = 0; $k -lt 8; $k++) { if (($x -band 1) -ne 0) { $x = 0xEDB88320 -bxor ($x -shr 1) } else { $x = $x -shr 1 } }
    $crcTable[$i] = $x
  }
  $keys = [uint64[]]@(0x12345678, 0x23456789, 0x34567890)
  $crcStep = { param([uint64]$c, [int]$b) return [uint64]($crcTable[[int](($c -bxor [uint64]$b) -band 0xFF)] -bxor ($c -shr 8)) }
  $update = {
    param([int]$b)
    $keys[0] = & $crcStep $keys[0] $b
    $keys[1] = ($keys[1] + ($keys[0] -band 0xFF)) -band 0xFFFFFFFF
    $keys[1] = [uint64]((([decimal]$keys[1] * 134775813) + 1) % 4294967296)
    $keys[2] = & $crcStep $keys[2] ([int](($keys[1] -shr 24) -band 0xFF))
  }
  foreach ($b in [System.Text.Encoding]::ASCII.GetBytes($password)) { & $update ([int]$b) }
  [uint32]$crc = [uint32]::MaxValue
  foreach ($b in $data) { $crc = $crcTable[[int](($crc -bxor $b) -band 0xFF)] -bxor ($crc -shr 8) }
  $crc = $crc -bxor 0xFFFFFFFF
  $plain = New-Object System.Collections.Generic.List[byte]
  for ($i = 0; $i -lt 11; $i++) { $plain.Add([byte]$i) }
  $plain.Add([byte](($crc -shr 24) -band 0xFF))
  $plain.AddRange($data)
  $enc = New-Object System.Collections.Generic.List[byte]
  foreach ($b in $plain) {
    $t = ($keys[2] -bor 2)
    $stream = [int]((($t * ($t -bxor 1)) -shr 8) -band 0xFF)
    $enc.Add([byte]($b -bxor $stream))
    & $update ([int]$b)
  }
  $nb = [System.Text.Encoding]::ASCII.GetBytes($name)
  $comp = $enc.ToArray()
  $ms = New-Object System.IO.MemoryStream
  $w = [System.IO.BinaryWriter]::new($ms)
  $w.Write([uint32]0x04034b50); $w.Write([uint16]20); $w.Write([uint16]1); $w.Write([uint16]0); $w.Write([uint16]0); $w.Write([uint16]0)
  $w.Write([uint32]$crc); $w.Write([uint32]$comp.Length); $w.Write([uint32]$data.Length); $w.Write([uint16]$nb.Length); $w.Write([uint16]0)
  $w.Write($nb); $w.Write($comp)
  $localSize = $ms.Length
  $w.Write([uint32]0x02014b50); $w.Write([uint16]20); $w.Write([uint16]20); $w.Write([uint16]1); $w.Write([uint16]0); $w.Write([uint16]0); $w.Write([uint16]0)
  $w.Write([uint32]$crc); $w.Write([uint32]$comp.Length); $w.Write([uint32]$data.Length); $w.Write([uint16]$nb.Length); $w.Write([uint16]0); $w.Write([uint16]0)
  $w.Write([uint16]0); $w.Write([uint16]0); $w.Write([uint32]0); $w.Write([uint32]0)
  $w.Write($nb)
  $cdSize = $ms.Length - $localSize
  $w.Write([uint32]0x06054b50); $w.Write([uint16]0); $w.Write([uint16]0); $w.Write([uint16]1); $w.Write([uint16]1); $w.Write([uint32]$cdSize); $w.Write([uint32]$localSize); $w.Write([uint16]0)
  $w.Flush()
  return ,$ms.ToArray()
}

function Set-CentralFlagOrMethod([byte[]]$zip, [int]$flagOr = -1, [int]$method = -1) {
  $d = [byte[]]$zip.Clone()
  for ($i = 0; $i -lt $d.Length - 4; $i++) {
    if ($d[$i] -eq 0x50 -and $d[$i + 1] -eq 0x4B -and $d[$i + 2] -eq 1 -and $d[$i + 3] -eq 2) {
      if ($flagOr -ge 0) { $d[$i + 8] = $d[$i + 8] -bor $flagOr }
      if ($method -ge 0) { $d[$i + 10] = [byte]$method; $d[$i + 11] = 0 }
      break
    }
  }
  return ,$d
}

try {
  $kinds = @("ascii", "le", "le-odd", "be", "be-odd")
  $bad = [ordered]@{
    "runneradmin" = "runneradmin"
    "D backslash" = "D:" + $B + "a" + $B + "x"
    "D slash" = "D:/a/x"
    "D mixed" = "D:" + $B + "a/x"
    "D doubled" = "D:" + $B + $B + "a" + $B + $B + "x"
    "UNC D share" = $B + $B + "localhost" + $B + "D$" + $B + "a" + $B + "x"
    "UNC C share" = $B + $B + "localhost" + $B + "C$" + $B + "Users" + $B + "bob"
    "C Users" = "C:" + $B + "Users" + $B + "bob"
    "C Users mixed" = "C:/Users" + $B + "bob"
    "packed D" = "failed to openD:" + $B + "a" + $B + "_temp" + $B + "build.c"
    "packed C" = "failed to openC:" + $B + "Users" + $B + "itm" + $B + "src" + $B + "lib.rs"
    "packed digit D" = "v2D:/a/x"
    "url D" = "D%3A%5Ca%5Cfoo"
    "url lower" = "d%3a%2fa%2ffoo"
    "url home" = "%2F" + "home" + "%2Frunner%2Fwork"
    "double url D" = "D%253A%255Ca%255Cwork"
    "plus Visual Studio" = "Microsoft+Visual+Studio"
    "hostedtoolcache" = "hostedtoolcache"
    "VC Tools MSVC" = "/VC" + $B + "Tools/MSVC" + $B + "14"
    "home runner" = "/" + "home/" + "runner/work"
    "home username2" = "/" + "home/" + "username2/x"
    "home bare" = "dir " + "/" + "home/" + ""
    "home angle runner" = "/" + "home/" + "<runner>/work"
    "home angle name" = "/" + "home/" + "<name>/models"
    "home dollar itm" = "/" + "home/" + "`$itm/x"
    "home dollar USER" = "/" + "home/" + "`$USER/x"
    "home brace" = "/" + "home/" + "`${HOME}/x"
    "home you dotdot" = "/" + "home/" + "you/../runner/work"
    "home you dot dotdot" = "/" + "home/" + "you/./../runner"
    "home you backslash dotdot" = "/" + "home/" + "you/.." + $B + "runner"
    "home you encoded dotdot" = "/" + "home/" + "you/%2e%2e/runner"
    "home you encoded slash" = "/" + "home/" + "you/..%2frunner"
    "home you double encoded dotdot" = "/" + "home/" + "you/%252e%252e/runner"
  }
  foreach ($label in $bad.Keys) {
    foreach ($k in $kinds) {
      Assert-Exit "detect $label [$k]" 1 $checker @((New-Sample (Get-Encoded $bad[$label] $k)))
    }
  }
  $clean = [ordered]@{
    "placeholder you" = "/" + "home/" + "you/"
    "placeholder user" = "/" + "home/" + "user/"
    "placeholder username" = $B + "home" + $B + "username" + $B
    "placeholder me" = "/" + "home/" + "me/"
    "trimmed registry" = $B + "registry" + $B + "src" + $B + "index.crates.io" + $B + "aws-lc" + $B + "crypto/bn/gcd.c"
    "rustc std" = "/rustc/9b00956e56009bab2aa15d7bff10916599e3d6d6/library/core/src/panicking.rs"
    "words" = "bitmap commitment"
    "cuda" = "C:" + $B + "Program Files" + $B + "NVIDIA GPU Computing Toolkit" + $B + "CUDA"
    "neutral" = "C:" + $B + "artificer" + $B + "desktop"
    "D ab" = "D:" + $B + "ab" + $B + "x"
    "homework" = "/homework/x"
    "plus literal" = "a+b+c"
  }
  foreach ($label in $clean.Keys) {
    foreach ($k in $kinds) {
      Assert-Exit "clean $label [$k]" 0 $checker @((New-Sample (Get-Encoded $clean[$label] $k)))
    }
  }

  # Profile component, including a backslash USERPROFILE on every platform.
  $prof = New-Sample ([System.Text.Encoding]::ASCII.GetBytes("x " + $B + "Users" + $B + "someone" + $B + "src"))
  Assert-Exit "profile backslash USERPROFILE" 1 $checker @($prof) @{ USERPROFILE = "C:" + $B + "Users" + $B + "someone" }
  Assert-Exit "profile slash USERPROFILE" 1 $checker @($prof) @{ USERPROFILE = "C:/Users/someone" }
  Assert-Exit "profile other USERPROFILE" 0 $checker @($prof) @{ USERPROFILE = "C:" + $B + "Users" + $B + "other" }

  $leak = [System.Text.Encoding]::ASCII.GetBytes("tail D:/a/runneradmin")
  $cleanText = [System.Text.Encoding]::ASCII.GetBytes("nothing to see here " * 20)

  # Zip archives.
  Assert-Exit "zip with leak" 1 $checker @((New-Sample (New-ZipBytes @(,@("leak.txt", $leak))) ".zip"))
  Assert-Exit "clean zip" 0 $checker @((New-Sample (New-ZipBytes @(,@("ok.txt", $cleanText))) ".zip"))
  $inner = New-ZipBytes @(,@("deep/bad.txt", $leak))
  Assert-Exit "nested zip with leak" 1 $checker @((New-Sample (New-ZipBytes @(,@("inner.zip", $inner))) ".zip"))
  $crypto = New-ZipCryptoZip "leak.txt" $leak "secret"
  Assert-Exit "ZipCrypto zip" 1 $checker @((New-Sample $crypto ".zip")) $null "encrypted"
  $plainZip = New-ZipBytes @(,@("leak.txt", $leak)) ([System.IO.Compression.CompressionLevel]::NoCompression)
  Assert-Exit "zip encryption flag" 1 $checker @((New-Sample (Set-CentralFlagOrMethod $plainZip 1) ".zip")) $null "encrypted"
  Assert-Exit "zip AES method" 1 $checker @((New-Sample (Set-CentralFlagOrMethod $plainZip -1 99) ".zip")) $null "AES"
  $stored = New-ZipBytes @(,@("a.txt", $cleanText)) ([System.IO.Compression.CompressionLevel]::NoCompression)
  $idx = [System.Text.Encoding]::ASCII.GetString($stored).IndexOf("nothing")
  $corrupt = [byte[]]$stored.Clone(); $corrupt[$idx] = $corrupt[$idx] -bxor 1
  Assert-Exit "zip stored CRC mismatch" 1 $checker @((New-Sample $corrupt ".zip")) $null "CRC mismatch"
  $deflated = New-ZipBytes @(,@("a.txt", $cleanText))
  $dcorrupt = [byte[]]$deflated.Clone(); $dcorrupt[37] = $dcorrupt[37] -bxor 0x55
  Assert-Exit "zip deflated corrupt data" 1 $checker @((New-Sample $dcorrupt ".zip"))
  Assert-Exit "zip truncated" 1 $checker @((New-Sample ([byte[]]$deflated[0..($deflated.Length - 31)]) ".zip"))
  Assert-Exit "zip slip" 1 $checker @((New-Sample (New-ZipBytes @(,@("../escape.txt", $cleanText))) ".zip"))

  # Gzip.
  $gz = New-GzipBytes ((Join-Bytes $cleanText $leak))
  Assert-Exit "gzip with leak" 1 $checker @((New-Sample $gz ".gz"))
  Assert-Exit "clean gzip" 0 $checker @((New-Sample (New-GzipBytes $cleanText) ".gz"))
  Assert-Exit "gzip truncated before trailing path" 1 $checker @((New-Sample ([byte[]]$gz[0..([int]($gz.Length / 2))]) ".gz")) $null "cannot extract gzip"
  $multi = (Join-Bytes (New-GzipBytes $cleanText) (New-GzipBytes $leak))
  Assert-Exit "multi-member gzip with leak in second member" 1 $checker @((New-Sample $multi ".gz"))
  Assert-Exit "multi-member gzip truncated second member" 1 $checker @((New-Sample ([byte[]]$multi[0..($multi.Length - 4)]) ".gz"))
  Assert-Exit "clean multi-member gzip" 0 $checker @((New-Sample ((Join-Bytes (New-GzipBytes $cleanText) (New-GzipBytes $cleanText))) ".gz"))
  $badCrc = [byte[]]$gz.Clone(); $badCrc[$badCrc.Length - 8] = $badCrc[$badCrc.Length - 8] -bxor 0xFF
  Assert-Exit "gzip CRC mismatch" 1 $checker @((New-Sample $badCrc ".gz")) $null "CRC mismatch"
  $badSize = [byte[]]$gz.Clone(); $badSize[$badSize.Length - 4] = $badSize[$badSize.Length - 4] -bxor 0xFF
  Assert-Exit "gzip ISIZE mismatch" 1 $checker @((New-Sample $badSize ".gz")) $null "size mismatch"
  Assert-Exit "gzip trailing junk" 1 $checker @((New-Sample ((Join-Bytes (New-GzipBytes $cleanText) ([byte[]](1..30)))) ".gz"))

  # Tar.
  Assert-Exit "clean tar" 0 $checker @((New-Sample (New-TarBytes @(,@("a.txt", $cleanText))) ".tar"))
  $tarLeak = New-TarBytes @(@("a.txt", $cleanText), @("b.txt", $leak))
  Assert-Exit "tar with leak" 1 $checker @((New-Sample $tarLeak ".tar"))
  Assert-Exit "tar truncated" 1 $checker @((New-Sample ([byte[]]$tarLeak[0..1600]) ".tar"))
  $tarBad = New-TarBytes @(,@("a.txt", $cleanText)); $tarBad[0] = $tarBad[0] -bxor 1
  Assert-Exit "tar bad header checksum" 1 $checker @((New-Sample $tarBad ".tar")) $null "checksum"
  Assert-Exit "clean tgz" 0 $checker @((New-Sample (New-GzipBytes (New-TarBytes @(,@("a.txt", $cleanText)))) ".tgz"))
  $tgz = New-GzipBytes $tarLeak
  Assert-Exit "tgz truncated" 1 $checker @((New-Sample ([byte[]]$tgz[0..($tgz.Length - 6)]) ".tgz"))

  # Unsupported archive types fail closed.
  $bz2 = [byte[]](@(0x42, 0x5A, 0x68, 0x39) + [System.Text.Encoding]::ASCII.GetBytes("whatever"))
  Assert-Exit "bzip2 magic" 1 $checker @((New-Sample $bz2 ".bin")) $null "cannot extract"
  Assert-Exit "bzip2 extension" 1 $checker @((New-Sample $cleanText ".bz2")) $null "cannot extract"
  Assert-Exit "xz magic" 1 $checker @((New-Sample ([byte[]](@(0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00, 0))) ".bin")) $null "cannot extract"

  # Caps, using a copy of the checker with small limits.
  $src = [System.IO.File]::ReadAllText($checker)
  $small = $src.Replace('$maxExpandedBytes = 2GB', '$maxExpandedBytes = 10MB').Replace('$maxExpandedEntries = 10000', '$maxExpandedEntries = 10').Replace('$maxDepth = 8', '$maxDepth = 3')
  if (-not ($small.Contains("10MB") -and $small.Contains('$maxExpandedEntries = 10') -and $small.Contains('$maxDepth = 3'))) { throw "could not lower the caps in the checker copy" }
  $smallPath = Join-Path $root "small-caps.ps1"
  [System.IO.File]::WriteAllText($smallPath, $small)
  $zeros = New-Object byte[] (6MB)
  Assert-Exit "gzip bomb over byte budget" 1 $smallPath @((New-Sample (New-GzipBytes (New-Object byte[] (12MB))) ".gz")) $null "exceeds"
  Assert-Exit "zip bomb over byte budget" 1 $smallPath @((New-Sample (New-ZipBytes @(@("a.bin", $zeros), @("b.bin", $zeros))) ".zip")) $null "exceeds"
  Assert-Exit "tar bomb over byte budget" 1 $smallPath @((New-Sample (New-TarBytes @(,@("big", (New-Object byte[] (12MB))))) ".tar")) $null "exceeds"
  $shared = New-ZipBytes @(@("a.gz", (New-GzipBytes $zeros)), @("b.gz", (New-GzipBytes $zeros)))
  Assert-Exit "shared budget across nested archives" 1 $smallPath @((New-Sample $shared ".zip")) $null "exceeds"
  $many = @(); for ($i = 0; $i -lt 12; $i++) { $many += ,@("f$i.txt", [byte[]](1, 2, 3)) }
  Assert-Exit "entry count cap" 1 $smallPath @((New-Sample (New-ZipBytes $many) ".zip")) $null "archive entries"
  Assert-Exit "under caps" 0 $smallPath @((New-Sample (New-ZipBytes @(,@("a.txt", $cleanText))) ".zip"))
  $deep = New-ZipBytes @(,@("a.txt", $cleanText))
  for ($i = 0; $i -lt 4; $i++) { $deep = New-ZipBytes @(,@("inner.zip", $deep)) }
  Assert-Exit "depth cap" 1 $smallPath @((New-Sample $deep ".zip")) $null "nested more than"
  $shallow = New-ZipBytes @(,@("inner.zip", (New-ZipBytes @(,@("a.txt", $cleanText)))))
  Assert-Exit "within depth" 0 $smallPath @((New-Sample $shallow ".zip"))

  # Placeholder followed by another segment is a hit; a bare placeholder is not.
  foreach ($t in @("you/models", "you/.cargo", "user/x", "you/itm", "you//models", "you/.")) {
    Assert-Exit "placeholder with child $t" 1 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("/" + "home/" + $t))))
  }
  Assert-Exit "placeholder with child, backslash" 1 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("/" + "home/" + "you" + $B + "models"))))
  Assert-Exit "placeholder with encoded child" 1 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("/" + "home/" + "you%2Fmodels"))))
  foreach ($t in @("you", "you/", "user/", "you/ ")) {
    Assert-Exit "bare placeholder $t" 0 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("see /" + "home/" + $t + " end"))))
  }
  Assert-Exit "placeholder lookalike you.evil" 1 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("/" + "home/" + "you.evil/"))))

  # Archives recognized by content under another name.
  Assert-Exit "zip under another name with leak" 1 $checker @((New-Sample (New-ZipBytes @(,@("a.txt", $leak))) ".bin"))
  Assert-Exit "gzip under another name with leak" 1 $checker @((New-Sample (New-GzipBytes $leak) ".dat"))
  $rar4 = [byte[]](@(0x52, 0x61, 0x72, 0x21, 0x1A, 0x07, 0x00) + [System.Text.Encoding]::ASCII.GetBytes("padding"))
  $rar5 = [byte[]](@(0x52, 0x61, 0x72, 0x21, 0x1A, 0x07, 0x01, 0x00) + [System.Text.Encoding]::ASCII.GetBytes("padding"))
  Assert-Exit "rar4 magic under another name" 1 $checker @((New-Sample $rar4 ".bin")) $null "cannot extract"
  Assert-Exit "rar5 magic under another name" 1 $checker @((New-Sample $rar5 ".bin")) $null "cannot extract"
  Assert-Exit "7z magic under another name" 1 $checker @((New-Sample ([byte[]](@(0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C) + [byte[]](0, 0))) ".bin")) $null "cannot extract"
  Assert-Exit "zstd magic under another name" 1 $checker @((New-Sample ([byte[]](@(0x28, 0xB5, 0x2F, 0xFD) + [byte[]](0, 0))) ".bin")) $null "cannot extract"
  Assert-Exit "rar text that is not a signature" 0 $checker @((New-Sample ([System.Text.Encoding]::ASCII.GetBytes("Rar! is not an archive")) ".bin"))

  # The default entry cap is reachable for both zip and tar.
  $over = @(); for ($i = 0; $i -lt 10001; $i++) { $over += ,@("f$i.txt", [byte[]](1)) }
  Assert-Exit "default entry cap for zip" 1 $checker @((New-Sample (New-ZipBytes $over) ".zip")) $null "archive entries"
  Assert-Exit "default entry cap for tar" 1 $checker @((New-Sample (New-TarBytes $over) ".tar")) $null "archive entries"
  $under = @(); for ($i = 0; $i -lt 20; $i++) { $under += ,@("f$i.txt", [byte[]](1)) }
  Assert-Exit "tar under the entry cap" 0 $checker @((New-Sample (New-TarBytes $under) ".tar"))

  # Missing file and empty directory fail.
  Assert-Exit "missing file" 1 $checker @((Join-Path $root "does-not-exist.bin"))
  $empty = Join-Path $root "empty"; [void][System.IO.Directory]::CreateDirectory($empty)
  Assert-Exit "empty directory" 1 $checker @($empty)
} finally {
  Remove-Item -Recurse -Force -LiteralPath $root -ErrorAction SilentlyContinue
}

foreach ($f in $script:failedCases) { Write-Host "FAIL $f" }
Write-Host ("path check tests: $script:passed passed, " + $script:failedCases.Count + " failed")
if ($script:failedCases.Count -gt 0) { exit 1 }
exit 0
