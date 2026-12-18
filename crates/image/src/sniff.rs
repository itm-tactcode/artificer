//! Format identification from magic bytes only (never a declared MIME type or file name).

/// The PNG file signature.
pub(crate) const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// What the leading bytes say the data is. Only [`Sniffed::Png`] and [`Sniffed::Jpeg`] are accepted; the other named
/// formats are recognized so that the refusal can name them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Sniffed {
    Png,
    Jpeg,
    Gif,
    WebP,
    Avif,
    Heif,
    Bmp,
    Tiff,
    JpegXl,
    Ico,
    Qoi,
    Unknown,
}

impl Sniffed {
    /// Short display name.
    pub fn name(self) -> &'static str {
        match self {
            Sniffed::Png => "PNG",
            Sniffed::Jpeg => "JPEG",
            Sniffed::Gif => "GIF",
            Sniffed::WebP => "WebP",
            Sniffed::Avif => "AVIF",
            Sniffed::Heif => "HEIF",
            Sniffed::Bmp => "BMP",
            Sniffed::Tiff => "TIFF",
            Sniffed::JpegXl => "JPEG XL",
            Sniffed::Ico => "ICO",
            Sniffed::Qoi => "QOI",
            Sniffed::Unknown => "unknown",
        }
    }
}

/// Identify `bytes` by their leading magic bytes.
pub fn sniff(bytes: &[u8]) -> Sniffed {
    let b = bytes;
    if b.starts_with(&PNG_SIGNATURE) {
        Sniffed::Png
    } else if b.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Sniffed::Jpeg
    } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        Sniffed::Gif
    } else if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Sniffed::WebP
    } else if b.len() >= 12 && &b[4..8] == b"ftyp" {
        // ISO base media file: the major brand says which.
        match &b[8..12] {
            b"avif" | b"avis" => Sniffed::Avif,
            b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1" | b"msf1" => {
                Sniffed::Heif
            }
            _ => Sniffed::Unknown,
        }
    } else if b.starts_with(&[0xFF, 0x0A])
        || b.starts_with(&[
            0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ])
    {
        Sniffed::JpegXl
    } else if b.starts_with(b"II*\0") || b.starts_with(b"MM\0*") {
        Sniffed::Tiff
    } else if b.starts_with(b"BM") {
        Sniffed::Bmp
    } else if b.starts_with(&[0, 0, 1, 0]) || b.starts_with(&[0, 0, 2, 0]) {
        Sniffed::Ico
    } else if b.starts_with(b"qoif") {
        Sniffed::Qoi
    } else {
        Sniffed::Unknown
    }
}
