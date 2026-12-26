use std::fmt;
use std::fs::File;
use std::ops::Deref;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};

use crate::model::config::LoadMethod;
use crate::model::error::{KenlmError, Result};

/// Contents of a model file, shared between clones of a model.
#[derive(Clone)]
pub(crate) enum ModelBytes {
    Read(Arc<Vec<u8>>),
    Mapped(Arc<Mmap>),
}

impl ModelBytes {
    pub(crate) fn load(mut file: File, method: LoadMethod) -> Result<Self> {
        let length = usize::try_from(file.metadata()?.len()).map_err(|_| {
            KenlmError::UnsupportedBinaryLayout("file exceeds address space".into())
        })?;
        let populate = match method {
            LoadMethod::Lazy => false,
            LoadMethod::PopulateOrLazy => true,
            // Only Linux can fault in a mapping up front; elsewhere read.
            LoadMethod::PopulateOrRead if cfg!(target_os = "linux") => true,
            LoadMethod::PopulateOrRead | LoadMethod::Read | LoadMethod::ParallelRead => {
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(length).map_err(|_| {
                    KenlmError::Io(std::io::Error::from(std::io::ErrorKind::OutOfMemory))
                })?;
                std::io::Read::read_to_end(&mut file, &mut bytes)?;
                return Ok(Self::Read(Arc::new(bytes)));
            }
        };
        if length == 0 {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        let mut options = MmapOptions::new();
        if populate {
            options.populate();
        }
        // SAFETY: the mapping is private and read-only. As with C++ KenLM, a
        // model file must not be modified in place while it is loaded; this
        // crate replaces model files by renaming, which keeps mappings intact.
        let mapping = unsafe { options.map_copy_read_only(&file) }?;
        Ok(Self::Mapped(Arc::new(mapping)))
    }
}

impl Deref for ModelBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Read(bytes) => bytes,
            Self::Mapped(mapping) => mapping,
        }
    }
}

impl fmt::Debug for ModelBytes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            Self::Read(_) => "Read",
            Self::Mapped(_) => "Mapped",
        };
        write!(formatter, "{kind}({} bytes)", self.len())
    }
}
