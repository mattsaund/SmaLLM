//! `smallm uninstall`: removes SmaLLM from this computer.
//!
//! The installers put one program file on a machine. Downloads go to one
//! folder of SmaLLM's own, settings to one file, and on Windows the
//! installer also adds the program's folder to the user's PATH. This
//! command removes all of that.
//! It lists what it will remove and asks before it removes anything.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use crate::args::{self, Args, Spec, switch};
use crate::modelfile::SUFFIX;
use crate::models::{self, human_bytes};
use crate::server::create::UPLOADS;

const SPECS: [Spec; 2] = [
    switch("yes", Some('y'), "Remove without asking first"),
    switch(
        "keep-models",
        None,
        "Leave downloaded models where they are",
    ),
];

pub fn help() -> String {
    format!(
        "Usage: smallm uninstall [options]\n\n\
         Removes SmaLLM from this computer: this program, the models it\n\
         downloaded and the folder they are kept in, and on Windows the PATH\n\
         entry the installer added. It lists what it will remove and asks\n\
         first.\n\n\
         Options:\n{}",
        args::describe(&SPECS)
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let program = std::env::current_exe()
        .map_err(|error| format!("cannot find this program's file: {error}"))?;
    let program = plain_path(program.canonicalize().unwrap_or(program));
    // A program that cargo built in a source checkout belongs to the
    // checkout, and `cargo clean` removes it.
    let in_checkout = program
        .components()
        .any(|part| part.as_os_str() == "target");
    let data = Data::find(
        models::models_dir(),
        &models::default_models_dir(),
        args.has("keep-models"),
    );

    println!("This removes:");
    if in_checkout {
        println!("  nothing of the program, which is a build in a source checkout");
    } else {
        println!("  the program, {}", program.display());
    }
    data.describe();
    let settings = crate::config::path();
    if settings.exists() {
        println!("  the settings, {}", settings.display());
    }
    // The installer puts the manual page beside the folder the program is in,
    // where the system's `man` looks.
    let manuals = match cfg!(target_os = "haiku") {
        true => "documentation/man/man1/smallm.1",
        false => "share/man/man1/smallm.1",
    };
    let manual = program
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join(manuals))
        .filter(|manual| !in_checkout && manual.exists());
    if let Some(manual) = &manual {
        println!("  the manual page, {}", manual.display());
    }
    if cfg!(windows) && !in_checkout {
        println!("  its folder from your PATH, where the installer added it");
    }

    if !args.has("yes") {
        if !std::io::stdin().is_terminal() {
            return Err("nothing was removed. Pass --yes to uninstall without being asked.".into());
        }
        print!("Remove all of this? [y/N] ");
        std::io::stdout().flush().ok();
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer).ok();
        if !matches!(answer.trim(), "y" | "Y" | "yes" | "Yes" | "YES") {
            println!("Nothing was removed.");
            return Ok(());
        }
    }

    data.remove()?;
    if settings.exists() {
        std::fs::remove_file(&settings)
            .map_err(|error| format!("could not remove {}: {error}", settings.display()))?;
        println!("Removed {}", settings.display());
        // The folder goes too, unless something else is kept in it.
        if let Some(folder) = settings.parent() {
            let _ = std::fs::remove_dir(folder);
        }
    }
    if let Some(manual) = &manual {
        std::fs::remove_file(manual)
            .map_err(|error| format!("could not remove {}: {error}", manual.display()))?;
        println!("Removed {}", manual.display());
    }
    if !in_checkout {
        if let Some(folder) = program.parent() {
            remove_from_path(folder);
        }
        remove_program(&program)?;
        println!("Removed {}", program.display());
    }
    println!("SmaLLM is uninstalled.");
    if !cfg!(windows) && !in_checkout {
        println!(
            "If you added {} to your PATH yourself, that line is still in your shell's profile.",
            program
                .parent()
                .map_or(String::new(), |folder| folder.display().to_string())
        );
    }
    Ok(())
}

/// A path as people write it. Windows gives canonical paths a `\\?\`
/// prefix that neither `cmd` nor the PATH setting expects.
fn plain_path(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => path,
    }
}

/// The downloads, and the folders they are kept in.
struct Data {
    /// The folder models are downloaded to.
    models: PathBuf,
    /// SmaLLM's own data folder, removed whole. `None` when the models
    /// folder was chosen, with `SMALLM_MODELS` or the `models` setting:
    /// that folder and the one around it may hold other files.
    owned: Option<PathBuf>,
    /// The model files and unfinished downloads in the models folder.
    files: Vec<PathBuf>,
    bytes: u64,
    /// Leave all of it alone.
    keep: bool,
}

impl Data {
    /// Looks at `models`, the models folder. Unless it is `default`, the
    /// folder SmaLLM uses when nothing chooses another, the user chose it,
    /// and only SmaLLM's files in it are removed.
    fn find(models: PathBuf, default: &Path, keep: bool) -> Data {
        let mut files = Vec::new();
        let mut bytes = 0;
        if let Ok(entries) = std::fs::read_dir(&models) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                let ours = [".gguf", ".gguf.part", SUFFIX];
                if ours.iter().any(|end| name.ends_with(end)) {
                    bytes += entry.metadata().map_or(0, |meta| meta.len());
                    files.push(path);
                }
            }
        }
        files.sort();
        // The default folder is `<data>/smallm/models`. Its parent is ours.
        // A chosen folder may sit in another folder named `smallm`, which is
        // not.
        let owned = if models == default {
            models
                .parent()
                .filter(|parent| parent.file_name().is_some_and(|name| name == "smallm"))
                .map(Path::to_path_buf)
        } else {
            None
        };
        Data {
            models,
            owned,
            files,
            bytes,
            keep,
        }
    }

    /// Says what [`remove`](Self::remove) will remove.
    fn describe(&self) {
        if self.keep {
            println!(
                "  no models: the {} in {} stay",
                plural(self.files.len(), "model file"),
                self.models.display()
            );
            return;
        }
        if !self.files.is_empty() {
            println!(
                "  {} in {}, {}",
                plural(self.files.len(), "model file"),
                self.models.display(),
                human_bytes(self.bytes)
            );
        }
        match &self.owned {
            Some(folder) if folder.exists() => println!("  the folder {}", folder.display()),
            _ => {}
        }
    }

    fn remove(&self) -> Result<(), String> {
        if self.keep {
            return Ok(());
        }
        let failed = |path: &Path, error: std::io::Error| {
            format!("could not remove {}: {error}", path.display())
        };
        match &self.owned {
            Some(folder) if folder.exists() => {
                std::fs::remove_dir_all(folder).map_err(|error| failed(folder, error))?;
                println!("Removed {}", folder.display());
            }
            _ => {
                for file in &self.files {
                    std::fs::remove_file(file).map_err(|error| failed(file, error))?;
                }
                // What clients sent to a server, and no model was made of.
                let _ = std::fs::remove_dir_all(self.models.join(UPLOADS));
                if !self.files.is_empty() {
                    println!(
                        "Removed {} from {}",
                        plural(self.files.len(), "model file"),
                        self.models.display()
                    );
                }
                // Gone only if nothing else was kept in it.
                let _ = std::fs::remove_dir(&self.models);
            }
        }
        Ok(())
    }
}

/// "1 model file", "3 model files".
fn plural(count: usize, thing: &str) -> String {
    if count == 1 {
        format!("1 {thing}")
    } else {
        format!("{count} {thing}s")
    }
}

/// Deletes the program's file. A running program on Unix can delete its
/// own file: the system keeps it until the program exits.
#[cfg(not(windows))]
fn remove_program(program: &Path) -> Result<(), String> {
    std::fs::remove_file(program)
        .map_err(|error| format!("could not remove {}: {error}", program.display()))
}

/// Deletes the program's file. Windows does not let a running program
/// delete itself, but it does let it be renamed. So the file is renamed
/// out of the way at once, and a separate, hidden `cmd` waits for this
/// program to exit and deletes it then.
#[cfg(windows)]
fn remove_program(program: &Path) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let renamed = program.with_extension("exe.removed");
    let doomed = match std::fs::rename(program, &renamed) {
        Ok(()) => renamed,
        Err(_) => program.to_path_buf(),
    };
    let line = format!(
        "/d /c ping -n 3 127.0.0.1 >nul & del /f /q \"{}\"",
        doomed.display()
    );
    std::process::Command::new("cmd.exe")
        .raw_arg(line)
        .creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW)
        .spawn()
        .map(drop)
        .map_err(|error| format!("could not remove {}: {error}", program.display()))
}

/// Takes `folder` out of the user's PATH, as the Windows installer put it
/// there. PowerShell edits the setting, as the installer did.
#[cfg(windows)]
fn remove_from_path(folder: &Path) {
    let folder = folder.display().to_string().replace('\'', "''");
    let script = format!(
        "$path = [Environment]::GetEnvironmentVariable('PATH', 'User'); \
         if ($path) {{ \
           $kept = @($path -split ';' | Where-Object {{ $_ -and $_ -ne '{folder}' }}); \
           [Environment]::SetEnvironmentVariable('PATH', ($kept -join ';'), 'User') \
         }}"
    );
    let _ = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status();
}

/// The Unix installers do not edit the PATH, so there is nothing to undo.
#[cfg(not(windows))]
fn remove_from_path(_folder: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh folder under the system's temporary folder.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("smallm-uninstall-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_default_folder_goes_whole() {
        let root = scratch("default");
        let models = root.join("smallm").join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("a.gguf"), [0u8; 10]).unwrap();
        std::fs::write(models.join("b.gguf.part"), [0u8; 5]).unwrap();

        let data = Data::find(models.clone(), &models, false);
        assert_eq!((data.files.len(), data.bytes), (2, 15));
        assert_eq!(data.owned.as_deref(), Some(root.join("smallm").as_path()));
        data.remove().unwrap();
        assert!(!root.join("smallm").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn windows_paths_lose_their_prefix() {
        let plain = plain_path(PathBuf::from(r"\\?\D:\a\smallm.exe"));
        assert_eq!(plain, PathBuf::from(r"D:\a\smallm.exe"));
        let shared = PathBuf::from(r"\\?\UNC\server\share\smallm.exe");
        assert_eq!(plain_path(shared.clone()), shared);
        assert_eq!(
            plain_path(PathBuf::from("/usr/bin/smallm")),
            PathBuf::from("/usr/bin/smallm")
        );
    }

    #[test]
    fn a_chosen_folder_keeps_other_files() {
        let models = scratch("custom");
        std::fs::write(models.join("a.gguf"), [0u8; 10]).unwrap();
        std::fs::write(models.join("b.modelfile"), "FROM a").unwrap();
        std::fs::write(models.join("notes.txt"), "mine").unwrap();
        std::fs::create_dir(models.join(UPLOADS)).unwrap();
        std::fs::write(models.join(UPLOADS).join("sha256-0"), [0u8; 4]).unwrap();

        let data = Data::find(models.clone(), &models.join("default"), false);
        assert!(data.owned.is_none());
        data.remove().unwrap();
        let left = std::fs::read_dir(&models).unwrap();
        let left: Vec<_> = left.map(|file| file.unwrap().file_name()).collect();
        assert_eq!(left, ["notes.txt"]);

        // Keeping the models removes nothing.
        std::fs::write(models.join("b.gguf"), [0u8; 3]).unwrap();
        Data::find(models.clone(), &models.join("default"), true)
            .remove()
            .unwrap();
        assert!(models.join("b.gguf").exists());
        std::fs::remove_dir_all(&models).unwrap();
    }

    /// A folder chosen in the settings, such as `/data/smallm/models`, can
    /// sit in a folder named `smallm` that holds other files. Only the
    /// model files go.
    #[test]
    fn a_chosen_folder_named_like_the_default_keeps_its_parent() {
        let root = scratch("named");
        let models = root.join("smallm").join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("a.gguf"), [0u8; 4]).unwrap();
        std::fs::write(root.join("smallm").join("photos.txt"), "mine").unwrap();

        let data = Data::find(models.clone(), &root.join("elsewhere"), false);
        assert!(data.owned.is_none());
        data.remove().unwrap();
        assert!(!models.exists());
        assert!(root.join("smallm").join("photos.txt").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
