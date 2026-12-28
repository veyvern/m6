use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=design/M6.ico");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let script = out.join("launcher.rc");
    let resource = out.join("launcher.res");
    fs::write(&script, "1 ICON \"design/M6.ico\"\n").unwrap();
    let status = Command::new("rc.exe")
        .args(["/nologo", "/fo"])
        .arg(&resource)
        .arg(script)
        .status()
        .expect("Windows SDK rc.exe is required to embed the M6 icon");
    assert!(status.success(), "M6 icon resource compilation failed");
    println!("cargo:rustc-link-arg={}", resource.display());
}
