# CI only (Windows): keep runner paths out of the C objects that aws-lc-sys (via cc or CMake) builds
# into the CLI. rustc's --remap-path-prefix (scripts/ci-remap.ps1) does not rewrite the C compiler's
# __FILE__ strings, so the C compiler gets its own path-trimming flags:
#   cl.exe:    /d1trimfile:<prefix>            (strips <prefix> from __FILE__, __FILEW__ and debug paths)
#   clang-cl:  /clang:-ffile-prefix-map=<prefix>=
#   clang/gcc: -ffile-prefix-map=<prefix>=
# The flags go into CL and _CL_ (read by cl.exe and clang-cl) and into CFLAGS (read by cc and CMake),
# appended to the job's $GITHUB_ENV. clang and gcc in GNU driver mode do not read CL or _CL_, so that
# branch sets only CFLAGS.
# A flag whose prefix contains a space is quoted, because CL and _CL_ are split at white space
# outside double quotes. The prefixes have no trailing backslash, so the closing quote is never
# escaped by a backslash before it. CFLAGS is split on spaces by cc without reading quotes.
# For cl.exe and clang-cl that does not matter: they read CL and _CL_, which carry the quoted flags,
# so a prefix with a space is left out of CFLAGS only.
# gcc and clang in GNU driver mode read only CFLAGS. When one of their prefixes contains a space,
# all their flags are written to a response file instead, one per line, each in double quotes with
# backslashes doubled, and CFLAGS gets "@<response file>". The response file goes in RUNNER_TEMP
# (or the temp folder), and the script fails if that folder's path contains white space, a quote or
# an @, or if a prefix contains a double quote.
# Prefixes, each in its backslash and forward-slash form, plus the 8.3 short form of each:
#   $CARGO_HOME             (registry sources; aws-lc-sys passes 8.3 paths on Windows)
#   $RUSTUP_HOME
#   %USERPROFILE%
#   REMAP_WORKSPACE, or $GITHUB_WORKSPACE when REMAP_WORKSPACE is empty, and $GITHUB_WORKSPACE
# The compiler is chosen the way cc chooses it: $CC, else clang-cl when
# CC_PREFER_CLANG_CL_OVER_MSVC is set to anything but 0/no/false, else cl.exe.
$ErrorActionPreference = "Stop"

function Trim-Path([string]$p) {
  if ([string]::IsNullOrEmpty($p)) { return $p }
  return $p.TrimEnd('\', '/')
}

$shortPathType = @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class ArtificerShortPath {
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
  static extern uint GetShortPathName(string longPath, StringBuilder shortPath, uint bufferLength);
  public static string Get(string path) {
    uint needed = GetShortPathName(path, null, 0);
    if (needed == 0) { return null; }
    StringBuilder sb = new StringBuilder((int)needed);
    uint written = GetShortPathName(path, sb, needed);
    if (written == 0) { return null; }
    return sb.ToString();
  }
}
"@
if (-not ("ArtificerShortPath" -as [type])) { Add-Type -TypeDefinition $shortPathType }

$prefixes = New-Object System.Collections.Generic.List[string]
function Add-Prefix([string]$p) {
  if ([string]::IsNullOrEmpty($p)) { return }
  $p = Trim-Path $p
  foreach ($form in @($p, ($p -replace '\\', '/'))) {
    if (-not [string]::IsNullOrEmpty($form) -and -not $prefixes.Contains($form)) { $prefixes.Add($form) }
  }
  $short = $null
  if (Test-Path -LiteralPath $p) { $short = [ArtificerShortPath]::Get($p) }
  if (-not [string]::IsNullOrEmpty($short)) {
    $short = Trim-Path $short
    foreach ($form in @($short, ($short -replace '\\', '/'))) {
      if (-not $prefixes.Contains($form)) { $prefixes.Add($form) }
    }
  }
}

$cargoHome = if (-not [string]::IsNullOrEmpty($env:CARGO_HOME)) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE ".cargo" }
$rustupHome = if (-not [string]::IsNullOrEmpty($env:RUSTUP_HOME)) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE ".rustup" }
$workspace = $env:REMAP_WORKSPACE
if ([string]::IsNullOrEmpty($workspace)) { $workspace = $env:GITHUB_WORKSPACE }
Add-Prefix $cargoHome
Add-Prefix $rustupHome
Add-Prefix $env:USERPROFILE
Add-Prefix $workspace
Add-Prefix $env:GITHUB_WORKSPACE

$cc = $env:CC
$preferClangCl = $env:CC_PREFER_CLANG_CL_OVER_MSVC
$useClangCl = $false
$useGnuClang = $false
if (-not [string]::IsNullOrEmpty($cc)) {
  $leaf = [System.IO.Path]::GetFileNameWithoutExtension($cc).ToLowerInvariant()
  if ($leaf -like "*clang-cl*") { $useClangCl = $true }
  elseif ($leaf -like "*clang*" -or $leaf -like "*gcc*") { $useGnuClang = $true }
} elseif (-not [string]::IsNullOrEmpty($preferClangCl) -and @("0", "no", "false") -notcontains $preferClangCl.ToLowerInvariant()) {
  $useClangCl = $true
}

# Quote a flag for CL and _CL_ when it contains white space. A trailing backslash would escape the
# closing quote, so it is doubled first (prefixes are trimmed, so this does not normally happen).
function Quote-Flag([string]$flag) {
  if ($flag -notmatch '\s') { return $flag }
  $body = $flag
  if ($body.EndsWith('\')) { $body = $body + '\' }
  return '"' + $body + '"'
}

$flags = New-Object System.Collections.Generic.List[string]
$quotedFlags = New-Object System.Collections.Generic.List[string]
$cflags = New-Object System.Collections.Generic.List[string]
$spaced = $false
foreach ($p in $prefixes) {
  if ($useClangCl) { $flag = "/clang:-ffile-prefix-map=$p=" }
  elseif ($useGnuClang) { $flag = "-ffile-prefix-map=$p=" }
  else { $flag = "/d1trimfile:$p" }
  $flags.Add($flag)
  $quotedFlags.Add((Quote-Flag $flag))
  if ($flag -match '\s') {
    $spaced = $true
    if (-not $useGnuClang) {
      Write-Warning "prefix contains a space, left out of CFLAGS (cc splits CFLAGS on spaces; CL and _CL_ carry the quoted flag): $p"
    }
  } else {
    $cflags.Add($flag)
  }
}
$addQuoted = [string]::Join(" ", $quotedFlags)
$addCflags = [string]::Join(" ", $cflags)

function Append-Env([string]$name, [string]$value) {
  $current = [Environment]::GetEnvironmentVariable($name)
  $merged = if ([string]::IsNullOrEmpty($current)) { $value } else { "$current $value" }
  [System.IO.File]::AppendAllText($env:GITHUB_ENV, "$name=$merged$([Environment]::NewLine)")
  Write-Host "Using $name=$merged"
}
if (-not $useGnuClang) {
  Append-Env "CL" $addQuoted
  Append-Env "_CL_" $addQuoted
}
if ($useGnuClang -and $spaced) {
  # gcc and clang read response files: white space separates arguments, quotes group them, and a
  # backslash escapes the next character, so backslashes are doubled inside the quotes.
  $rspDir = if (-not [string]::IsNullOrEmpty($env:RUNNER_TEMP)) { $env:RUNNER_TEMP } else { [System.IO.Path]::GetTempPath() }
  $rspDir = $rspDir.TrimEnd('\', '/')
  if ($rspDir -match '[\s"@]') { Write-Error "response file folder contains white space, a quote or @: $rspDir"; exit 1 }
  $lines = New-Object System.Collections.Generic.List[string]
  foreach ($flag in $flags) {
    if ($flag.Contains('"')) { Write-Error "flag contains a double quote: $flag"; exit 1 }
    $lines.Add('"' + $flag.Replace('\', '\\') + '"')
  }
  $rsp = Join-Path $rspDir "artificer-c-prefix-map.rsp"
  [System.IO.File]::WriteAllLines($rsp, $lines)
  Write-Host "Wrote ${rsp}:"
  foreach ($line in $lines) { Write-Host "  $line" }
  $addCflags = "@" + $rsp
}
Append-Env "CFLAGS" $addCflags
