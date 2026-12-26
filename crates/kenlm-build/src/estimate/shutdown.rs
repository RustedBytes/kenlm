use std::sync::atomic::{AtomicBool, Ordering};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Makes all running estimations of this process stop with
/// [`CountError::Interrupted`](crate::CountError::Interrupted).
///
/// This is safe to call from any thread. Later estimations stop, too, until
/// [`clear_shutdown_request`] is called.
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

/// Withdraws [`request_shutdown`].
pub fn clear_shutdown_request() {
    SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
}

pub(crate) fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}
