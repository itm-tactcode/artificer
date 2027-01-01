# CI only (Windows): fail when a built binary or packaged file still contains runner paths. Checks
# each file given as an argument, or every file under a directory given as an argument (for example
# the extracted desktop zip), for:
#   - the runner user profile directory name (and its 8.3 short form), as a whole path component,
#     and the fixed GitHub-hosted runner names "runneradmin" and "RUNNER~1"
#   - the runner profile directory "C:\Users\" (any mix of separators, doubled separators, and the
#     admin-share form "\\<host>\C$\Users\")
#   - the GitHub Actions Windows workspace root "D:\a\" (any mix of separators, doubled separators,
#     and the admin-share form "\\<host>\D$\a\")
#   - "hostedtoolcache" and the Visual Studio install paths "Microsoft Visual Studio" and
#     "\VC\Tools\MSVC\" (any mix of separators)
#   - the Unix home prefix ("/" + "home/") and its backslash form, except documentation
#     placeholders (see below), and the local home paths under that prefix and under "C:\Users\"
#     (the bare user name is not checked: it occurs inside ordinary words such as "bitmap")
# Matching ignores case and covers ASCII, UTF-16LE and UTF-16BE, each at either byte alignment.
# Prints every hit with its offset. A directory with no files fails.
#
# Before matching, URL escapes are decoded (%5C, %2F, %3A and the other %XX escapes, either hex
# case), so "D%3A%5Ca%5C" is checked as "D:\a\". Decoding runs twice, so double-encoded text
# such as "D%253A%255Ca%255C" is decoded too, and "+" is read as a space, so
# "Microsoft+Visual+Studio" is checked as "Microsoft Visual Studio".
#
# Drive letters are matched even when a letter or digit comes right before them, because Rust
# packs string literals back to back ("failed to open" followed by "D:\a\...").
#
# Unix home paths: a home prefix is a hit unless the path component right after it is exactly one
# of the documentation placeholder names "you", "user", "username", "youruser", "yourusername",
# "your-user", "your_user", "me" or "name", and that placeholder is the last segment of the path.
# So "/" + "home/you" and "/" + "home/you/" are not hits, whether followed by the end of the text
# or by a non-path character such as a space or a quote. A placeholder followed by any
# further segment is a hit, so "/" + "home/you/models" and "/" + "home/you/.cargo" are hits, as is
# "/" + "home/you/../runner" (including URL-encoded and backslash forms). Any other component,
# such as "runner", a real user name, "<name>", "<runner>" or "$USER", is a hit, and so is a home
# prefix followed by nothing.
#
# Archives: a file that is a zip archive (by content, or by a .zip/.nupkg/.jar extension), a gzip
# file, or a tar archive is also scanned through its extracted contents, recursively, up to 8
# levels deep. An archive that cannot be extracted fails the check. The archive file itself is
# scanned as well, which covers its entry names.
#
# Extraction fails closed: encrypted zip entries (general-purpose bit 0 or the AES method 99),
# zip entries whose length or CRC32 does not match, truncated or corrupt gzip members (each
# member's CRC32 and ISIZE trailer is checked, including later members of a multi-member file),
# truncated tar archives and tar headers with a bad checksum, and archive types this check cannot
# extract (bzip2, xz, 7z, zstd, rar) all fail the check. All extracted content of one run shares
# one byte budget, and the number of extracted entries is capped; exceeding either fails.
$ErrorActionPreference = "Stop"
if ($args.Count -eq 0) { Write-Error "usage: ci-check-windows-paths.ps1 <file-or-directory> [<file-or-directory> ...]"; exit 2 }

$shortPathType = @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class ArtificerShortPathCheck {
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
  static extern uint GetShortPathName(string longPath, StringBuilder shortPath, uint bufferLength);
  public static string Get(string path) {
    uint needed = GetShortPathName(path, null, 0);
    if (needed == 0) { return null; }
    StringBuilder sb = new StringBuilder((int)needed);
    if (GetShortPathName(path, sb, needed) == 0) { return null; }
    return sb.ToString();
  }
}
"@
if (-not ("ArtificerShortPathCheck" -as [type])) { Add-Type -TypeDefinition $shortPathType }
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.ZipFile
Add-Type -AssemblyName System.Formats.Tar

$crcType = @"
using System;
public sealed class ArtificerPathCheckCrc32 {
  static readonly uint[] Table = MakeTable();
  uint c = 0xFFFFFFFFu;
  static uint[] MakeTable() {
    uint[] t = new uint[256];
    for (uint i = 0; i < 256; i++) {
      uint x = i;
      for (int k = 0; k < 8; k++) { x = (x & 1) != 0 ? 0xEDB88320u ^ (x >> 1) : x >> 1; }
      t[i] = x;
    }
    return t;
  }
  public void Update(byte[] data, int count) {
    for (int i = 0; i < count; i++) { c = Table[(c ^ data[i]) & 0xFF] ^ (c >> 8); }
  }
  public uint Value { get { return c ^ 0xFFFFFFFFu; } }
  public static uint Compute(byte[] data) {
    ArtificerPathCheckCrc32 h = new ArtificerPathCheckCrc32();
    h.Update(data, data.Length);
    return h.Value;
  }
}
"@
if (-not ("ArtificerPathCheckCrc32" -as [type])) { Add-Type -TypeDefinition $crcType }

# Walks a raw deflate stream to find where it ends. DeflateStream reads ahead into its buffer,
# so the underlying stream position cannot tell where a gzip member's trailer starts.
$deflateType = @"
public static class ArtificerPathCheckDeflate {
  static readonly int[] LenBase = {3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
  static readonly int[] LenExtra = {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
  static readonly int[] DistBase = {1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
  static readonly int[] DistExtra = {0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
  static readonly int[] ClOrder = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

  class Bits {
    public byte[] D; public int Pos; public int Buf; public int Count;
    public int Read(int n) {
      while (Count < n) {
        if (Pos >= D.Length) throw new System.IO.InvalidDataException("deflate data is truncated");
        Buf |= D[Pos++] << Count; Count += 8;
      }
      int v = Buf & ((1 << n) - 1); Buf >>= n; Count -= n; return v;
    }
    public void Align() { Buf = 0; Count = 0; }
  }
  class Huff {
    public int[] Counts = new int[16]; public int[] Symbols;
  }
  static Huff Build(int[] lengths, int n) {
    Huff h = new Huff(); h.Symbols = new int[n];
    for (int i = 0; i < n; i++) h.Counts[lengths[i]]++;
    h.Counts[0] = 0;
    int left = 1;
    for (int len = 1; len < 16; len++) { left <<= 1; left -= h.Counts[len]; if (left < 0) throw new System.IO.InvalidDataException("invalid deflate Huffman code"); }
    int[] offs = new int[16];
    for (int len = 1; len < 15; len++) offs[len + 1] = offs[len] + h.Counts[len];
    for (int i = 0; i < n; i++) if (lengths[i] != 0) h.Symbols[offs[lengths[i]]++] = i;
    return h;
  }
  static int Decode(Bits b, Huff h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
      code |= b.Read(1);
      int count = h.Counts[len];
      if (code - first < count) return h.Symbols[index + (code - first)];
      index += count; first = (first + count) << 1; code <<= 1;
    }
    throw new System.IO.InvalidDataException("invalid deflate code");
  }
  static void Codes(Bits b, Huff lit, Huff dist, ref long produced) {
    for (;;) {
      int sym = Decode(b, lit);
      if (sym < 256) { produced++; continue; }
      if (sym == 256) return;
      sym -= 257;
      if (sym >= 29) throw new System.IO.InvalidDataException("invalid deflate length code");
      int len = LenBase[sym] + b.Read(LenExtra[sym]);
      int ds = Decode(b, dist);
      if (ds >= 30) throw new System.IO.InvalidDataException("invalid deflate distance code");
      int d = DistBase[ds] + b.Read(DistExtra[ds]);
      if (d > produced) throw new System.IO.InvalidDataException("deflate distance too far back");
      produced += len;
    }
  }
  // Returns the number of bytes the deflate stream starting at offset occupies.
  public static int CompressedLength(byte[] data, int offset) {
    Bits b = new Bits(); b.D = data; b.Pos = offset;
    long produced = 0;
    for (;;) {
      int last = b.Read(1);
      int type = b.Read(2);
      if (type == 0) {
        b.Align();
        if (b.Pos + 4 > data.Length) throw new System.IO.InvalidDataException("deflate data is truncated");
        int len = data[b.Pos] | (data[b.Pos + 1] << 8);
        int nlen = data[b.Pos + 2] | (data[b.Pos + 3] << 8);
        if ((len ^ 0xFFFF) != nlen) throw new System.IO.InvalidDataException("invalid stored deflate block");
        b.Pos += 4;
        if (b.Pos + len > data.Length) throw new System.IO.InvalidDataException("deflate data is truncated");
        b.Pos += len; produced += len;
      } else if (type == 1) {
        int[] ll = new int[288];
        for (int i = 0; i < 144; i++) ll[i] = 8;
        for (int i = 144; i < 256; i++) ll[i] = 9;
        for (int i = 256; i < 280; i++) ll[i] = 7;
        for (int i = 280; i < 288; i++) ll[i] = 8;
        int[] dl = new int[30]; for (int i = 0; i < 30; i++) dl[i] = 5;
        Codes(b, Build(ll, 288), Build(dl, 30), ref produced);
      } else if (type == 2) {
        int nlit = b.Read(5) + 257, ndist = b.Read(5) + 1, ncl = b.Read(4) + 4;
        if (nlit > 286 || ndist > 30) throw new System.IO.InvalidDataException("invalid deflate code counts");
        int[] cl = new int[19];
        for (int i = 0; i < ncl; i++) cl[ClOrder[i]] = b.Read(3);
        Huff clh = Build(cl, 19);
        int[] lengths = new int[nlit + ndist];
        int k = 0;
        while (k < lengths.Length) {
          int sym = Decode(b, clh);
          if (sym < 16) lengths[k++] = sym;
          else if (sym == 16) { if (k == 0) throw new System.IO.InvalidDataException("invalid deflate repeat"); int prev = lengths[k - 1]; int rep = 3 + b.Read(2); while (rep-- > 0 && k < lengths.Length) lengths[k++] = prev; }
          else if (sym == 17) { int rep = 3 + b.Read(3); while (rep-- > 0 && k < lengths.Length) lengths[k++] = 0; }
          else { int rep = 11 + b.Read(7); while (rep-- > 0 && k < lengths.Length) lengths[k++] = 0; }
        }
        int[] dl = new int[ndist]; System.Array.Copy(lengths, nlit, dl, 0, ndist);
        int[] ll = new int[nlit]; System.Array.Copy(lengths, 0, ll, 0, nlit);
        bool any = false; for (int i = 0; i < nlit; i++) if (ll[i] != 0) any = true;
        if (!any) throw new System.IO.InvalidDataException("deflate literal code is empty");
        Codes(b, Build(ll, nlit), Build(dl, ndist), ref produced);
      } else throw new System.IO.InvalidDataException("reserved deflate block type");
      if (last != 0) break;
    }
    int partial = b.Count % 8;
    return b.Pos - offset - (b.Count / 8);
  }
}
"@
if (-not ("ArtificerPathCheckDeflate" -as [type])) { Add-Type -TypeDefinition $deflateType }

# Plain substring needles.
$needles = New-Object System.Collections.Generic.List[string]
function Add-Needle([string]$n) {
  if ([string]::IsNullOrEmpty($n)) { return }
  foreach ($have in $needles) { if ($have.ToLowerInvariant() -eq $n.ToLowerInvariant()) { return } }
  $needles.Add($n)
}
Add-Needle "runneradmin"
Add-Needle "RUNNER~1"
Add-Needle "hostedtoolcache"
Add-Needle "Microsoft Visual Studio"

# Pattern needles. S matches a run of path separators, including mixed and doubled ones.
$S = '[\\/]+'
$rxOpts = [System.Text.RegularExpressions.RegexOptions]::IgnoreCase -bor [System.Text.RegularExpressions.RegexOptions]::CultureInvariant
$patterns = New-Object System.Collections.Generic.List[object]
function Add-Pattern([string]$label, [string]$regex) {
  $patterns.Add(@($label, [regex]::new($regex, $rxOpts)))
}
# Drive path, or admin-share path \\<host>\X$\..., followed by the given tail pattern.
function Drive-OrShare([string]$drive, [string]$tail) {
  return "(?:" + $drive + ":" + $S + "|" + $S + "[^\\/]+" + $S + $drive + '\$+' + $S + ")" + $tail
}
Add-Pattern 'C:\Users\' (Drive-OrShare "C" ("Users" + $S))
Add-Pattern 'D:\a\' (Drive-OrShare "D" ("a" + $S))
Add-Pattern '\VC\Tools\MSVC\' ($S + "VC" + $S + "Tools" + $S + "MSVC" + $S)
$homeRegex = [regex]::new($S + "home(?:" + $S + "|$)(?<comp>[^\\/\s\x00`"']*)", $rxOpts)
$homeLabel = '/' + 'home/'
$placeholders = @("you", "user", "username", "youruser", "yourusername", "your-user", "your_user", "me", "name")

if (-not [string]::IsNullOrEmpty($env:USERPROFILE)) {
  $profilePath = $env:USERPROFILE.TrimEnd('\', '/')
  $names = @(($profilePath -split '[\\\\/]')[-1])
  if (Test-Path -LiteralPath $profilePath) {
    $short = [ArtificerShortPathCheck]::Get($profilePath)
    if (-not [string]::IsNullOrEmpty($short)) { $names += (($short.TrimEnd('\', '/') -split '[\\\\/]')[-1]) }
  }
  $seen = @()
  foreach ($name in $names) {
    if ([string]::IsNullOrEmpty($name)) { continue }
    if ($seen -contains $name.ToLowerInvariant()) { continue }
    $seen += $name.ToLowerInvariant()
    Add-Pattern ("profile component " + $name) ($S + [regex]::Escape($name) + "(?:" + $S + "|$|[\s\x00`"'])")
  }
}
$shown = @($needles) + @($patterns | ForEach-Object { $_[0] }) + @($homeLabel + " (except documentation placeholders)")
Write-Host ("Checking for: " + [string]::Join(", ", $shown))

# Latin-1 maps every byte to the character with the same value, so a character index is a byte offset.
$latin1 = [System.Text.Encoding]::GetEncoding(28591)
$utf16be = [System.Text.Encoding]::BigEndianUnicode

function Find-All([string]$hay, [string]$needle) {
  $hits = New-Object System.Collections.Generic.List[int]
  $at = $hay.IndexOf($needle, [System.StringComparison]::OrdinalIgnoreCase)
  while ($at -ge 0) {
    $hits.Add($at)
    if ($at + 1 -ge $hay.Length) { break }
    $at = $hay.IndexOf($needle, $at + 1, [System.StringComparison]::OrdinalIgnoreCase)
  }
  return ,$hits
}

# True when any path segment follows position $start, after one or more separators. Trailing
# separators followed by the end of the text or by a non-path character do not count.
# URL escapes are already decoded and both separators are recognized.
function Test-SegmentAfter([string]$hay, [int]$start) {
  $i = $start
  if ($i -ge $hay.Length -or ($hay[$i] -ne '\' -and $hay[$i] -ne '/')) { return $false }
  while ($i -lt $hay.Length -and ($hay[$i] -eq '\' -or $hay[$i] -eq '/')) { $i++ }
  if ($i -ge $hay.Length) { return $false }
  $c = $hay[$i]
  if ([char]::IsWhiteSpace($c) -or $c -eq [char]0 -or $c -eq '"' -or $c -eq "'") { return $false }
  return $true
}

function Test-Placeholder([string]$comp) {
  if ([string]::IsNullOrEmpty($comp)) { return $false }
  $c = $comp.ToLowerInvariant()
  if ($placeholders -contains $c) { return $true }
  return $false
}

# Decode URL escapes: "+" as a space, and %XX escapes, twice so double-encoded text is decoded.
# Returns the decoded text and, for each decoded character, the index of the character it came
# from in the original text, so hits are reported at their offset in the original text.
function Decode-UrlOnce([string]$s, $inMap, [bool]$plusAsSpace) {
  $sb = New-Object System.Text.StringBuilder
  $map = New-Object System.Collections.Generic.List[int]
  $i = 0
  while ($i -lt $s.Length) {
    $ch = $s[$i]
    $origin = if ($null -ne $inMap) { $inMap[$i] } else { $i }
    if ($ch -eq '%' -and $i + 2 -lt $s.Length -and ([string]$s[$i + 1]) -match '^[0-9A-Fa-f]$' -and ([string]$s[$i + 2]) -match '^[0-9A-Fa-f]$') {
      [void]$sb.Append([char][Convert]::ToInt32($s.Substring($i + 1, 2), 16))
      $map.Add($origin)
      $i += 3
    } else {
      if ($plusAsSpace -and $ch -eq '+') { $ch = ' ' }
      [void]$sb.Append($ch)
      $map.Add($origin)
      $i += 1
    }
  }
  return ,@($sb.ToString(), $map)
}

function Decode-Url([string]$s) {
  if ($s.IndexOf('%') -lt 0 -and $s.IndexOf('+') -lt 0) { return ,@($s, $null) }
  $first = Decode-UrlOnce $s $null $true
  $second = Decode-UrlOnce $first[0] $first[1] $false
  return ,@($second[0], $second[1])
}

function Report([string]$label, [string]$file, [string]$view, [System.Collections.Generic.List[int]]$hits) {
  $shownHits = ($hits | Select-Object -First 5 | ForEach-Object { "0x{0:x}" -f $_ }) -join ", "
  Write-Host ("{0}: {1} hit(s) of '{2}' ({3}) at {4}" -f $file, $hits.Count, $label, $view, $shownHits)
}

function Offset-Of([int]$index, $map, [int]$scale, [int]$shift) {
  $orig = if ($null -ne $map) { $map[$index] } else { $index }
  return $orig * $scale + $shift
}

# Returns the number of hits in one decoded view. The view is scanned in windows of $scanChunk
# characters, each extended by $scanOverlap characters on both sides, and a match counts only when
# it starts inside the window. This keeps the memory used by matching bounded for large files.
$scanChunk = 1MB
$scanOverlap = 64KB
function Scan-View([string]$file, [string]$viewName, [string]$text, [int]$scale, [int]$shift) {
  if ($text.Length -eq 0) { return 0 }
  $total = 0
  $found = @{}
  $start = 0
  while ($start -lt $text.Length) {
    $from = [math]::Max(0, $start - $scanOverlap)
    $to = [math]::Min($text.Length, $start + $scanChunk + $scanOverlap)
    $piece = $text.Substring($from, $to - $from)
    $decoded = Decode-Url $piece
    $hay = $decoded[0]
    $map = $decoded[1]
    $limit = $start + $scanChunk
    foreach ($n in $needles) {
      foreach ($h in (Find-All $hay $n)) {
        $at = $from + $h
        if ($null -ne $map) { $at = $from + $map[$h] }
        if ($at -lt $start -or $at -ge $limit) { continue }
        $key = $n + "@" + $at
        if ($found.ContainsKey($key)) { continue }
        $found[$key] = $true
        if (-not $script:viewHits.ContainsKey($n)) { $script:viewHits[$n] = New-Object System.Collections.Generic.List[int] }
        $script:viewHits[$n].Add(($at * $scale + $shift))
        $total++
      }
    }
    foreach ($p in $patterns) {
      foreach ($m in $p[1].Matches($hay)) {
        $at = $from + $m.Index
        if ($null -ne $map) { $at = $from + $map[$m.Index] }
        if ($at -lt $start -or $at -ge $limit) { continue }
        $key = $p[0] + "@" + $at
        if ($found.ContainsKey($key)) { continue }
        $found[$key] = $true
        if (-not $script:viewHits.ContainsKey($p[0])) { $script:viewHits[$p[0]] = New-Object System.Collections.Generic.List[int] }
        $script:viewHits[$p[0]].Add(($at * $scale + $shift))
        $total++
      }
    }
    foreach ($m in $homeRegex.Matches($hay)) {
      $at = $from + $m.Index
      if ($null -ne $map) { $at = $from + $map[$m.Index] }
      if ($at -lt $start -or $at -ge $limit) { continue }
      $comp = $m.Groups["comp"].Value
      if ((Test-Placeholder $comp) -and -not (Test-SegmentAfter $hay ($m.Index + $m.Length))) { continue }
      $key = $homeLabel + "@" + $at
      if ($found.ContainsKey($key)) { continue }
      $found[$key] = $true
      if (-not $script:viewHits.ContainsKey($homeLabel)) { $script:viewHits[$homeLabel] = New-Object System.Collections.Generic.List[int] }
      $script:viewHits[$homeLabel].Add(($at * $scale + $shift))
      $total++
    }
    $start += $scanChunk
  }
  foreach ($label in @($needles) + @($patterns | ForEach-Object { $_[0] }) + @($homeLabel)) {
    if ($script:viewHits.ContainsKey($label)) {
      Report $label $file $viewName $script:viewHits[$label]
      $script:viewHits.Remove($label)
    }
  }
  return $total
}

# Builds one decoded view at a time, so the decoded copies of a file are not all held together.
function Get-View([byte[]]$bytes, [int]$index) {
  $len = $bytes.Length
  switch ($index) {
    0 { return , @("ASCII", $latin1.GetString($bytes), 1, 0) }
    1 { if ($len -ge 2) { return , @("UTF-16LE", [System.Text.Encoding]::Unicode.GetString($bytes, 0, $len - ($len % 2)), 2, 0) } }
    2 { if ($len -ge 2) { return , @("UTF-16BE", $utf16be.GetString($bytes, 0, $len - ($len % 2)), 2, 0) } }
    3 { if ($len -ge 3) { return , @("UTF-16LE odd offset", [System.Text.Encoding]::Unicode.GetString($bytes, 1, ($len - 1) - (($len - 1) % 2)), 2, 1) } }
    4 { if ($len -ge 3) { return , @("UTF-16BE odd offset", $utf16be.GetString($bytes, 1, ($len - 1) - (($len - 1) % 2)), 2, 1) } }
  }
  return $null
}

$script:failed = $false
$script:tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("artificer-path-check-" + [guid]::NewGuid().ToString("N"))
$script:extractCount = 0
$maxDepth = 8
# One budget for all extracted content of one run, counted while streaming, plus a cap on the
# number of extracted entries. Exceeding either fails the check.
$maxExpandedBytes = 2GB
$maxExpandedEntries = 10000
$script:expandedBytes = [long]0
$script:expandedEntries = 0
$script:viewHits = @{}

function Add-Entry() {
  $script:expandedEntries += 1
  if ($script:expandedEntries -gt $maxExpandedEntries) { throw "more than $maxExpandedEntries archive entries" }
}

function Get-U16([byte[]]$b, [int]$at) { return [int]$b[$at] -bor ([int]$b[$at + 1] -shl 8) }
function Get-U32([byte[]]$b, [int]$at) { return [uint32]([uint64]$b[$at] -bor ([uint64]$b[$at + 1] -shl 8) -bor ([uint64]$b[$at + 2] -shl 16) -bor ([uint64]$b[$at + 3] -shl 24)) }

# Copy a stream to a new file, counting bytes against the shared budget and stopping as soon as
# the budget is exceeded.
# Returns the number of bytes written and their CRC32.
function Copy-Capped([System.IO.Stream]$src, [string]$target) {
  $out = [System.IO.File]::Create($target)
  $hasher = [ArtificerPathCheckCrc32]::new()
  [long]$written = 0
  try {
    $buffer = New-Object byte[] 81920
    while (($n = $src.Read($buffer, 0, $buffer.Length)) -gt 0) {
      $script:expandedBytes += $n
      if ($script:expandedBytes -gt $maxExpandedBytes) { throw "expanded archive content exceeds $maxExpandedBytes bytes" }
      $out.Write($buffer, 0, $n)
      $hasher.Update($buffer, $n)
      $written += $n
    }
  } finally { $out.Dispose() }
  return @($written, $hasher.Value)
}

# Resolve an archive entry name under the extraction folder, refusing absolute paths and "..".
function Get-EntryTarget([string]$dest, [string]$name) {
  $name = $name -replace '\\', '/'
  if ($name.StartsWith('/') -or $name -match '^[A-Za-z]:') { throw "archive entry has an absolute path: $name" }
  $parts = @($name.Split('/') | Where-Object { $_ -ne "" -and $_ -ne "." })
  if ($parts -contains "..") { throw "archive entry escapes the extraction folder: $name" }
  if ($parts.Count -eq 0) { return $null }
  return Join-Path $dest ([string]::Join([System.IO.Path]::DirectorySeparatorChar, $parts))
}


# Check every central-directory record: encryption flag (bit 0) and AES compression method 99.
function Test-ZipHeaders([byte[]]$b) {
  $eocd = -1
  for ($i = $b.Length - 22; $i -ge 0 -and $i -ge $b.Length - 22 - 65535; $i--) {
    if ($b[$i] -eq 0x50 -and $b[$i + 1] -eq 0x4B -and $b[$i + 2] -eq 0x05 -and $b[$i + 3] -eq 0x06) { $eocd = $i; break }
  }
  if ($eocd -lt 0) { throw "zip end of central directory not found" }
  $count = Get-U16 $b ($eocd + 10)
  $cdOffset = Get-U32 $b ($eocd + 16)
  if ($count -eq 0xFFFF -or $cdOffset -eq 4294967295 -or (Get-U16 $b ($eocd + 8)) -eq 0xFFFF) { throw "zip64 archives are not supported by this check" }
  $p = [int]$cdOffset
  for ($n = 0; $n -lt $count; $n++) {
    if ($p + 46 -gt $b.Length -or -not ($b[$p] -eq 0x50 -and $b[$p + 1] -eq 0x4B -and $b[$p + 2] -eq 0x01 -and $b[$p + 3] -eq 0x02)) { throw "zip central directory is corrupt" }
    $flags = Get-U16 $b ($p + 8)
    $method = Get-U16 $b ($p + 10)
    if (($flags -band 1) -ne 0 -or ($flags -band 0x40) -ne 0) { throw "zip entry is encrypted and cannot be scanned" }
    if ($method -eq 99) { throw "zip entry uses AES encryption and cannot be scanned" }
    $p += 46 + (Get-U16 $b ($p + 28)) + (Get-U16 $b ($p + 30)) + (Get-U16 $b ($p + 32))
  }
}

function Expand-Zip([string]$file, [string]$dest) {
  Test-ZipHeaders ([System.IO.File]::ReadAllBytes($file))
  $fs = [System.IO.File]::OpenRead($file)
  $zip = $null
  try {
    $zip = [System.IO.Compression.ZipArchive]::new($fs, [System.IO.Compression.ZipArchiveMode]::Read, $false)
    # AES-encrypted entries use method 99 and set the encryption flag, so the flag check covers them.
    foreach ($entry in $zip.Entries) {
      Add-Entry
      if ($entry.IsEncrypted) { throw "zip entry is encrypted and cannot be scanned: $($entry.FullName)" }
      $target = Get-EntryTarget $dest $entry.FullName
      if ($null -eq $target) { continue }
      if ($entry.FullName.EndsWith('/') -or $entry.FullName.EndsWith('\\')) { [void][System.IO.Directory]::CreateDirectory($target); continue }
      [void][System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($target))
      $in = $entry.Open()
      try { $checked = Copy-Capped $in $target } finally { $in.Dispose() }
      if ($checked[0] -ne $entry.Length) { throw "zip entry length mismatch: $($entry.FullName)" }
      if ($checked[1] -ne [uint32]$entry.Crc32) { throw "zip entry CRC mismatch: $($entry.FullName)" }
    }
  } finally { if ($null -ne $zip) { $zip.Dispose() }; $fs.Dispose() }
}

function Get-ArchiveKind([string]$path, [byte[]]$bytes) {
  if ($bytes.Length -ge 4 -and $bytes[0] -eq 0x50 -and $bytes[1] -eq 0x4B -and (($bytes[2] -eq 3 -and $bytes[3] -eq 4) -or ($bytes[2] -eq 5 -and $bytes[3] -eq 6))) { return "zip" }
  if ($bytes.Length -ge 2 -and $bytes[0] -eq 0x1F -and $bytes[1] -eq 0x8B) { return "gzip" }
  if ($bytes.Length -ge 262) {
    $magic = $latin1.GetString($bytes, 257, 5)
    if ($magic -eq "ustar") { return "tar" }
  }
  $ext = [System.IO.Path]::GetExtension($path).ToLowerInvariant()
  if (@(".zip", ".nupkg", ".jar") -contains $ext) { return "zip" }
  if (@(".gz", ".tgz") -contains $ext) { return "gzip" }
  if ($ext -eq ".tar") { return "tar" }
  if ($bytes.Length -ge 3 -and $bytes[0] -eq 0x42 -and $bytes[1] -eq 0x5A -and $bytes[2] -eq 0x68) { return "unsupported" }
  if ($bytes.Length -ge 6 -and $bytes[0] -eq 0xFD -and $bytes[1] -eq 0x37 -and $bytes[2] -eq 0x7A -and $bytes[3] -eq 0x58 -and $bytes[4] -eq 0x5A -and $bytes[5] -eq 0x00) { return "unsupported" }
  if ($bytes.Length -ge 6 -and $bytes[0] -eq 0x37 -and $bytes[1] -eq 0x7A -and $bytes[2] -eq 0xBC -and $bytes[3] -eq 0xAF -and $bytes[4] -eq 0x27 -and $bytes[5] -eq 0x1C) { return "unsupported" }
  if ($bytes.Length -ge 4 -and $bytes[0] -eq 0x28 -and $bytes[1] -eq 0xB5 -and $bytes[2] -eq 0x2F -and $bytes[3] -eq 0xFD) { return "unsupported" }
  # RAR 4 signature "Rar!\x1a\x07\x00" and RAR 5 signature "Rar!\x1a\x07\x01\x00".
  if ($bytes.Length -ge 7 -and $bytes[0] -eq 0x52 -and $bytes[1] -eq 0x61 -and $bytes[2] -eq 0x72 -and $bytes[3] -eq 0x21 -and $bytes[4] -eq 0x1A -and $bytes[5] -eq 0x07 -and ($bytes[6] -eq 0x00 -or ($bytes[6] -eq 0x01 -and $bytes.Length -ge 8 -and $bytes[7] -eq 0x00))) { return "unsupported" }
  if (@(".bz2", ".tbz", ".tbz2", ".xz", ".txz", ".7z", ".zst", ".rar") -contains $ext) { return "unsupported" }
  return $null
}


# Decompress every gzip member, checking each member's header, CRC32 and ISIZE trailer.
# Throws on truncated, corrupt or trailing data that is not another gzip member.
function Expand-Gzip([byte[]]$bytes, [string]$target) {
  $out = [System.IO.File]::Create($target)
  try {
    $pos = 0
    $members = 0
    while ($pos -lt $bytes.Length) {
      if ($bytes.Length - $pos -lt 18) { throw "gzip member is truncated" }
      if ($bytes[$pos] -ne 0x1F -or $bytes[$pos + 1] -ne 0x8B) { throw "unexpected data after gzip member" }
      if ($bytes[$pos + 2] -ne 8) { throw "unsupported gzip compression method" }
      $flg = $bytes[$pos + 3]
      if (($flg -band 0xE0) -ne 0) { throw "reserved gzip header bits set" }
      $p = $pos + 10
      if (($flg -band 4) -ne 0) {
        if ($p + 2 -gt $bytes.Length) { throw "gzip member is truncated" }
        $p += 2 + (Get-U16 $bytes $p)
      }
      foreach ($bit in @(8, 16)) {
        if (($flg -band $bit) -ne 0) {
          while ($p -lt $bytes.Length -and $bytes[$p] -ne 0) { $p++ }
          $p++
        }
      }
      if (($flg -band 2) -ne 0) { $p += 2 }
      if ($p -ge $bytes.Length) { throw "gzip member is truncated" }
      $clen = [ArtificerPathCheckDeflate]::CompressedLength($bytes, $p)
      $ms = [System.IO.MemoryStream]::new($bytes, $p, $clen)
      $ds = [System.IO.Compression.DeflateStream]::new($ms, [System.IO.Compression.CompressionMode]::Decompress)
      $hasher = [ArtificerPathCheckCrc32]::new()
      $size = [long]0
      try {
        $buffer = New-Object byte[] 81920
        while (($n = $ds.Read($buffer, 0, $buffer.Length)) -gt 0) {
          $script:expandedBytes += $n
          if ($script:expandedBytes -gt $maxExpandedBytes) { throw "expanded archive content exceeds $maxExpandedBytes bytes" }
          $out.Write($buffer, 0, $n)
          $size += $n
          $hasher.Update($buffer, $n)
        }
      } finally { $ds.Dispose() }
      $end = $p + $clen
      $ms.Dispose()
      if ($bytes.Length - $end -lt 8) { throw "gzip member is truncated before its trailer" }
      $wantCrc = Get-U32 $bytes $end
      $wantSize = Get-U32 $bytes ($end + 4)
      if ($hasher.Value -ne $wantCrc) { throw "gzip CRC mismatch" }
      if ([uint32]($size % 4294967296) -ne $wantSize) { throw "gzip size mismatch" }
      $members++
      $pos = $end + 8
    }
    if ($members -eq 0) { throw "no gzip member" }
  } finally { $out.Dispose() }
}

# Check a tar archive by reading it from disk one 512-byte block at a time. Every header checksum
# must match, every entry's data must be present, the entry cap must not be exceeded, and the
# archive must end with the two zero blocks; otherwise this throws.
function Read-TarStream([string]$file) {
  $fs = [System.IO.File]::OpenRead($file)
  try {
    if ($fs.Length -eq 0 -or ($fs.Length % 512) -ne 0) { throw "tar archive is truncated" }
    $block = New-Object byte[] 512
    $zeros = 0
    $entries = 0
    while ($fs.Position -lt $fs.Length) {
      Read-Full $fs $block 512
      $empty = $true
      for ($i = 0; $i -lt 512; $i++) { if ($block[$i] -ne 0) { $empty = $false; break } }
      if ($empty) {
        $zeros++
        if ($zeros -ge 2) {
          $rest = New-Object byte[] 65536
          while (($n = $fs.Read($rest, 0, $rest.Length)) -gt 0) {
            for ($i = 0; $i -lt $n; $i++) { if ($rest[$i] -ne 0) { throw "tar archive has data after its end marker" } }
          }
          break
        }
        continue
      }
      if ($zeros -gt 0) { throw "tar archive has data after its end marker" }
      $unsigned = 0
      $signed = 0
      for ($i = 0; $i -lt 512; $i++) {
        $v = [int]$block[$i]
        if ($i -ge 148 -and $i -lt 156) { $v = 32 }
        $unsigned += $v
        if ($v -gt 127) { $signed += $v - 256 } else { $signed += $v }
      }
      $field = ($latin1.GetString($block, 148, 8)).Trim([char]0, ' ')
      $stored = 0
      try { $stored = [Convert]::ToInt32($field, 8) } catch { throw "tar header checksum is unreadable" }
      if ($stored -ne $unsigned -and $stored -ne $signed) { throw "tar header checksum mismatch" }
      [long]$size = Get-TarSize $block
      $type = [char]$block[156]
      $dataBlocks = [long]([math]::Ceiling($size / 512.0) * 512)
      if ($fs.Position + $dataBlocks -gt $fs.Length) { throw "tar entry data is truncated" }
      # Extended headers belong to the entry that follows them.
      if ($type -eq 'L' -or $type -eq 'x' -or $type -eq 'g' -or $type -eq 'K') {
        $fs.Position += $dataBlocks
        continue
      }
      $entries++
      if ($script:expandedEntries + $entries -gt $maxExpandedEntries) { throw "more than $maxExpandedEntries archive entries" }
      $fs.Position += $dataBlocks
    }
    if ($zeros -lt 2) { throw "tar archive is truncated before its end marker" }
  } finally { $fs.Dispose() }
}

function Read-Full([System.IO.Stream]$s, [byte[]]$buffer, [int]$count) {
  $got = 0
  while ($got -lt $count) {
    $n = $s.Read($buffer, $got, $count - $got)
    if ($n -le 0) { throw "tar archive is truncated" }
    $got += $n
  }
}

function Get-TarSize([byte[]]$block) {
  [long]$size = 0
  if (($block[124] -band 0x80) -ne 0) {
    for ($i = 125; $i -lt 136; $i++) { $size = ($size * 256) + $block[$i] }
  } else {
    $sf = ($latin1.GetString($block, 124, 12)).Trim([char]0, ' ')
    if ($sf.Length -gt 0) {
      try { $size = [Convert]::ToInt64($sf, 8) } catch { throw "tar entry size is unreadable" }
    }
  }
  if ($size -lt 0) { throw "tar entry size is invalid" }
  return $size
}

function Expand-Tar([string]$file, [string]$dest) {
  Read-TarStream $file
  $fs = [System.IO.File]::OpenRead($file)
  $reader = [System.Formats.Tar.TarReader]::new($fs, $true)
  try {
    while ($null -ne ($entry = $reader.GetNextEntry())) {
      Add-Entry
      $target = Get-EntryTarget $dest $entry.Name
      if ($null -eq $target) { continue }
      if ($entry.EntryType -eq [System.Formats.Tar.TarEntryType]::Directory) { [void][System.IO.Directory]::CreateDirectory($target); continue }
      if ($null -eq $entry.DataStream) { continue }
      [void][System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($target))
      [void](Copy-Capped $entry.DataStream $target)
    }
  } finally { $reader.Dispose(); $fs.Dispose() }
}

# Scan one file, then its archive contents if it is an archive.
function Scan-File([string]$file, [string]$label, [int]$depth) {
  $bytes = [System.IO.File]::ReadAllBytes($file)
  $total = 0
  for ($vi = 0; $vi -lt 5; $vi++) {
    $view = Get-View $bytes $vi
    if ($null -eq $view) { continue }
    $total += Scan-View $label $view[0] $view[1] $view[2] $view[3]
    $view = $null
  }
  if ($total -gt 0) { Write-Host "error: runner paths in $label"; $script:failed = $true }
  else { Write-Host ($label + ": no runner paths") }

  $kind = Get-ArchiveKind $file $bytes
  if ($null -eq $kind) { return }
  if ($kind -eq "unsupported") { Write-Host "error: $label is an archive type this check cannot extract, so its contents cannot be scanned"; $script:failed = $true; return }
  if ($depth -ge $maxDepth) { Write-Host "error: $label is an archive nested more than $maxDepth levels deep"; $script:failed = $true; return }
  $script:extractCount += 1
  $dest = Join-Path $script:tempRoot ("x" + $script:extractCount)
  [void][System.IO.Directory]::CreateDirectory($dest)
  try {
    if ($kind -eq "zip") {
      Expand-Zip $file $dest
    } elseif ($kind -eq "gzip") {
      Add-Entry
      $innerName = [System.IO.Path]::GetFileNameWithoutExtension($file)
      if ([string]::IsNullOrEmpty($innerName)) { $innerName = "content" }
      Expand-Gzip $bytes (Join-Path $dest $innerName)
    } else {
      $bytes = $null
      [GC]::Collect()
      Expand-Tar $file $dest
    }
  } catch {
    Write-Host "error: cannot extract $kind archive ${label}: $($_.Exception.Message)"
    $script:failed = $true
    return
  }
  Write-Host ("{0}: extracted {1} archive for scanning" -f $label, $kind)
  $innerFiles = @(Get-ChildItem -LiteralPath $dest -Recurse -File -Force | Sort-Object FullName)
  foreach ($f in $innerFiles) {
    $rel = $f.FullName.Substring($dest.Length).TrimStart([System.IO.Path]::DirectorySeparatorChar, '/')
    Scan-File $f.FullName ($label + "!" + $rel) ($depth + 1)
  }
}

# Expand directories into the files they contain.
$files = New-Object System.Collections.Generic.List[string]
foreach ($arg in $args) {
  if (Test-Path -LiteralPath $arg -PathType Container) {
    $inner = @(Get-ChildItem -LiteralPath $arg -Recurse -File -Force | Sort-Object FullName | ForEach-Object { $_.FullName })
    if ($inner.Count -eq 0) { Write-Host "error: $arg contains no files"; $script:failed = $true; continue }
    foreach ($f in $inner) { $files.Add($f) }
  } else {
    $files.Add($arg)
  }
}

try {
  foreach ($file in $files) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { Write-Host "error: $file not found"; $script:failed = $true; continue }
    Scan-File (Resolve-Path -LiteralPath $file).ProviderPath $file 0
  }
} finally {
  if (Test-Path -LiteralPath $script:tempRoot) { Remove-Item -Recurse -Force -LiteralPath $script:tempRoot }
}
if ($script:failed) { exit 1 }
exit 0
