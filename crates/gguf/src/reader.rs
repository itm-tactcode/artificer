//! Low-level little-endian binary reader over a byte slice.

use crate::error::{Error, Result};
use crate::types::{
    MetadataArray, MetadataValue, ValueType, MAX_ARRAY_DEPTH, MAX_ARRAY_LEN, MAX_METADATA_BUDGET,
    MAX_STRING_LEN, METADATA_BUDGET_PER_FILE_BYTE, MIN_METADATA_BUDGET,
};

/// Cursor over a contiguous byte buffer (typically a memory-mapped GGUF file).
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Decoded-metadata bytes this reader may still allocate (see `MIN_METADATA_BUDGET`).
    budget: usize,
    /// The budget this reader started with, for error messages.
    limit: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let budget = data
            .len()
            .saturating_mul(METADATA_BUDGET_PER_FILE_BYTE)
            .clamp(MIN_METADATA_BUDGET, MAX_METADATA_BUDGET);
        Self {
            data,
            pos: 0,
            budget,
            limit: budget,
        }
    }

    /// Spend `n` bytes of the decoded-metadata budget, or refuse before allocating them.
    fn charge(&mut self, n: u64) -> Result<()> {
        match usize::try_from(n)
            .ok()
            .and_then(|n| self.budget.checked_sub(n))
        {
            Some(left) => {
                self.budget = left;
                Ok(())
            }
            None => Err(Error::MetadataTooLarge {
                limit: self.limit,
                file_len: self.data.len(),
                offset: self.position(),
            }),
        }
    }

    pub fn position(&self) -> u64 {
        self.pos as u64
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn need(&self, n: usize) -> Result<()> {
        if self.remaining() < n {
            return Err(Error::UnexpectedEof {
                offset: self.pos as u64,
                needed: n,
            });
        }
        Ok(())
    }

    pub fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        self.need(n)?;
        let start = self.pos;
        self.pos += n;
        Ok(&self.data[start..self.pos])
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        let b = self.read_exact(1)?;
        Ok(b[0])
    }

    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    pub fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    pub fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    pub fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    pub fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(Error::InvalidBool(v)),
        }
    }

    /// Read a GGUF string: `u64` length + UTF-8 bytes (not null-terminated).
    pub fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(Error::StringTooLong {
                len,
                offset: self.position(),
            });
        }
        let len = len as usize;
        let offset = self.position();
        let bytes = self.read_exact(len)?;
        let s =
            std::str::from_utf8(bytes).map_err(|source| Error::InvalidUtf8 { offset, source })?;
        Ok(s.to_owned())
    }

    /// Read a metadata value of the given type.
    pub fn read_value(&mut self, ty: ValueType) -> Result<MetadataValue> {
        self.read_value_in(ty, 0)
    }

    /// `open_arrays` is how many arrays enclose this value (0 at the top level of a key).
    fn read_value_in(&mut self, ty: ValueType, open_arrays: u32) -> Result<MetadataValue> {
        Ok(match ty {
            ValueType::U8 => MetadataValue::U8(self.read_u8()?),
            ValueType::I8 => MetadataValue::I8(self.read_i8()?),
            ValueType::U16 => MetadataValue::U16(self.read_u16()?),
            ValueType::I16 => MetadataValue::I16(self.read_i16()?),
            ValueType::U32 => MetadataValue::U32(self.read_u32()?),
            ValueType::I32 => MetadataValue::I32(self.read_i32()?),
            ValueType::F32 => MetadataValue::F32(self.read_f32()?),
            ValueType::Bool => MetadataValue::Bool(self.read_bool()?),
            ValueType::String => MetadataValue::String(self.read_string()?),
            ValueType::U64 => MetadataValue::U64(self.read_u64()?),
            ValueType::I64 => MetadataValue::I64(self.read_i64()?),
            ValueType::F64 => MetadataValue::F64(self.read_f64()?),
            ValueType::Array => MetadataValue::Array(self.read_array_in(open_arrays)?),
        })
    }

    /// Read an array: element type, length, then elements.
    ///
    /// `open_arrays` is how many arrays enclose this one (0 for a key's own value).
    fn read_array_in(&mut self, open_arrays: u32) -> Result<MetadataArray> {
        // Checked before anything else is read, so recursion depth is bounded by a constant
        // whatever the file contains.
        if open_arrays >= MAX_ARRAY_DEPTH {
            return Err(Error::ArrayNestingTooDeep {
                max: MAX_ARRAY_DEPTH,
                offset: self.position(),
            });
        }
        let type_id = self.read_u32()?;
        let element_type =
            ValueType::from_u32(type_id).ok_or(Error::InvalidMetadataType(type_id))?;
        let len = self.read_u64()?;
        if len > MAX_ARRAY_LEN {
            return Err(Error::ArrayTooLarge {
                len,
                offset: self.position(),
            });
        }
        // The count is untrusted: every element needs at least `min_encoded_len` bytes in the
        // file, so a count the remaining bytes cannot hold is refused before anything is
        // reserved. (`len` <= MAX_ARRAY_LEN, so the product cannot overflow a u64.)
        let min_bytes = len * element_type.min_encoded_len();
        let remaining = self.remaining() as u64;
        if min_bytes > remaining {
            return Err(Error::ArrayExceedsFile {
                len,
                min_bytes,
                remaining,
                offset: self.position(),
            });
        }
        // Each decoded element is a `MetadataValue` (32 bytes) however small it was in the
        // file; charge them all to the file-wide budget before reserving, so the reservation
        // below is bounded by the budget rather than by the file's claim.
        self.charge(len.saturating_mul(std::mem::size_of::<MetadataValue>() as u64))?;
        let mut values = Vec::with_capacity(len as usize);
        for _ in 0..len {
            // Nested arrays are allowed by the spec, up to MAX_ARRAY_DEPTH levels.
            let v = self.read_value_in(element_type, open_arrays + 1)?;
            if let MetadataValue::String(s) = &v {
                self.charge(s.len() as u64)?;
            }
            values.push(v);
        }
        Ok(MetadataArray {
            element_type,
            values,
        })
    }

    /// Read a typed metadata key-value pair: key, type, value.
    pub fn read_metadata_kv(&mut self) -> Result<(String, MetadataValue)> {
        let key = self.read_string()?;
        let type_id = self.read_u32()?;
        let ty = ValueType::from_u32(type_id).ok_or(Error::InvalidMetadataType(type_id))?;
        let value = self.read_value(ty)?;
        Ok((key, value))
    }
}
