//! The journal: the G-code that puts the printer back as it was, written in a file before anything is changed.
//! When the program dies during a test, the file is still there, and `shaketune restore` plays it.
//!
//! Its first line restores the G-code state that the test saved under a name of its own. A host that restarted since
//! does not know this name: it is back to its config, and there is nothing to restore.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde_json::json;

use crate::error::{Code, Failure};

fn file_error(path: &Path) -> impl Fn(std::io::Error) -> Failure + '_ {
    move |error| Failure::with(Code::FileError, json!({ "path": path, "error": error.kind().to_string() }))
}

/// Write the journal. It only gets its name once it is complete and on the disk, and never takes the place of the
/// journal of another test
pub fn write(path: &Path, lines: &[String]) -> Result<(), Failure> {
    // Two programs that start together each write their own file
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = File::create(&temporary).map_err(file_error(path))?;
    file.write_all((lines.join("\n") + "\n").as_bytes()).map_err(file_error(path))?;
    file.sync_all().map_err(file_error(path))?;
    // A link fails when its name exists, which a rename does not
    let linked = fs::hard_link(&temporary, path);
    fs::remove_file(&temporary).map_err(file_error(path))?;
    linked.map_err(|error| match error.kind() {
        std::io::ErrorKind::AlreadyExists => Failure::with(Code::NotRestored, json!({ "journal": path })),
        _ => file_error(path)(error),
    })
}

/// The lines of a journal, or nothing when there is no journal
pub fn read(path: &Path) -> Result<Option<Vec<String>>, Failure> {
    match fs::read_to_string(path) {
        Ok(content) => Ok(Some(content.lines().filter(|line| !line.is_empty()).map(str::to_string).collect())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(file_error(path)(error)),
    }
}

pub fn remove(path: &Path) -> Result<(), Failure> {
    fs::remove_file(path).map_err(file_error(path))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn a_journal_never_takes_the_place_of_another_one_nor_of_what_another_program_writes() {
        let folder = std::env::temp_dir().join(format!("shaketune-journal-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("journal");
        // Another program is writing its own journal
        fs::write(folder.join("journal.tmp"), "theirs\n").unwrap();

        write(&path, &["first".to_string(), "second".to_string()]).unwrap();
        assert_eq!(read(&path).unwrap(), Some(vec!["first".to_string(), "second".to_string()]));
        assert_eq!(write(&path, &["other".to_string()]).unwrap_err().code, Code::NotRestored);
        assert_eq!(fs::read_to_string(&path).unwrap(), "first\nsecond\n");
        assert_eq!(fs::read_to_string(folder.join("journal.tmp")).unwrap(), "theirs\n");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);

        remove(&path).unwrap();
        assert_eq!(read(&path).unwrap(), None);
        fs::remove_dir_all(&folder).unwrap();
    }
}
