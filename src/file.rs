//! Bounded reads for untrusted local files.
//!
//! Metadata is checked before opening so FIFOs, sockets, devices, and directories are
//! rejected without blocking a reader. On Linux the open is non-blocking, so a path that
//! is swapped for a FIFO after the metadata check cannot block either; the opened file is
//! checked again before reading. The read itself is capped independently of the metadata
//! length, because a file can grow or report a misleading size.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Open `path` read-only without letting a FIFO peer block the opener. O_NONBLOCK has no
/// effect on regular files, which the post-open metadata check still requires.
fn open_read_only(path: &Path) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Linux O_NONBLOCK from asm-generic/fcntl.h; the project targets Linux terminals.
        options.custom_flags(0o4000);
    }
    options.open(path)
}

/// Read at most `max_bytes` from a regular file, following symlinks to their target.
/// One extra byte is read to distinguish an exact-cap file from an oversize one.
pub(crate) fn read_regular(path: &Path, max_bytes: usize) -> io::Result<Vec<u8>> {
    // `metadata` follows a symlink, so a symlink to a regular file remains supported.
    let metadata = std::fs::metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", path.display()),
        ));
    }

    let file = open_read_only(path)?;
    // Recheck the opened description as well; the pathname may have changed between
    // the first check and open. The cap, not this metadata length, bounds the read.
    if !file.metadata()?.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", path.display()),
        ));
    }
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut limited = file.take(cap);
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file exceeds {max_bytes} bytes"),
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn a_symlink_to_a_regular_file_is_followed() {
        let dir = std::env::temp_dir().join(format!("d-persona-file-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the fixture directory is created");
        let target = dir.join("target.txt");
        std::fs::File::create(&target)
            .and_then(|mut file| file.write_all(b"card"))
            .expect("the target is written");
        #[cfg(unix)]
        {
            let link = dir.join("link.txt");
            std::os::unix::fs::symlink(&target, &link).expect("the symlink is created");
            assert_eq!(
                read_regular(&link, 16).expect("the symlink target reads"),
                b"card"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
