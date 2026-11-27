use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid value: {what}")]
    InvalidValue { what: &'static str },
    #[error("length mismatch for {what}: expected {expected}, got {got}")]
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("out of bounds for {what}: idx={idx}, len={len}")]
    OutOfBounds {
        what: &'static str,
        idx: usize,
        len: usize,
    },
    #[error("unsupported: {what}")]
    Unsupported { what: &'static str },
    #[error("{what}: {source}")]
    WithContext {
        what: &'static str,
        #[source]
        source: Box<CoreError>,
    },
}

impl CoreError {
    pub fn context(self, what: &'static str) -> Self {
        Self::WithContext {
            what,
            source: Box::new(self),
        }
    }
}

pub type CoreResult<T> = Result<T, CoreError>;

pub trait CoreResultExt<T> {
    fn with_context(self, what: &'static str) -> CoreResult<T>;
}

impl<T> CoreResultExt<T> for CoreResult<T> {
    fn with_context(self, what: &'static str) -> CoreResult<T> {
        self.map_err(|e| e.context(what))
    }
}
