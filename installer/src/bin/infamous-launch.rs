//! `inFamous.exe`: the launcher. A modern native Windows launcher (eframe/egui) for the game's settings:
//! Display, Graphics, Performance, Controls, Game and Files & Logs, with quick presets. Play writes the
//! settings to `settings.ini`, passes the launcher-only performance options as environment overrides and
//! starts the game the way `installer/launch.txt` says, without a console window.
//!
//! `inFamous.exe --play` skips the window and starts the game straight away (the old behaviour).
//!
//! Dev builds (infamous-recomp/play_pgo.cmd): `infamous-launch.exe --settings-only --cwd <dir> --exe <game exe>`
//! shows the same window, saves `<dir>/settings.ini` and exits 0 on Play (the script then starts the
//! game itself), or exits 1 when the window is closed. Defaults come from the calling script's environment.
#![cfg_attr(windows, windows_subsystem = "windows")]
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg_attr(not(windows), allow(dead_code))]
const REPO_URL: &str = "https://github.com/whompay/inFAMOUSreborn";
#[cfg_attr(not(windows), allow(dead_code))]
const REPO_TEXT: &str = "github.com/whompay/inFAMOUSreborn";

// ---- launch.txt ------------------------------------------------------------------------------

fn message(text: &str) {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        extern "system" {
            fn MessageBoxW(
                hwnd: *mut core::ffi::c_void,
                text: *const u16,
                caption: *const u16,
                kind: u32,
            ) -> i32;
        }
        let w = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
        let (t, c) = (w(text), w("inFamous"));
        // SAFETY: both strings are NUL-terminated UTF-16; MB_OK | MB_ICONERROR.
        unsafe { MessageBoxW(core::ptr::null_mut(), t.as_ptr(), c.as_ptr(), 0x10) };
    }
    #[cfg(not(windows))]
    eprintln!("{text}");
}

fn resolve(root: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        pb
    } else {
        p.split('/')
            .filter(|s| !s.is_empty())
            .fold(root.to_path_buf(), |a, s| a.join(s))
    }
}

struct Launch {
    root: PathBuf,
    exe: PathBuf,
    cwd: PathBuf,
    args: Vec<PathBuf>,
    env: Vec<(String, String)>,
    out: Option<String>,
    err: Option<String>,
    /// `--settings-only`: Play just saves and returns to the calling script.
    settings_only: bool,
}

impl Launch {
    fn load() -> Result<Self, String> {
        let me = std::env::current_exe().map_err(|e| e.to_string())?;
        let root = me.parent().ok_or("no folder")?.to_path_buf();
        let cfg = root.join("installer").join("launch.txt");
        let txt = std::fs::read_to_string(&cfg).map_err(|_| {
            "The game has not been built yet.\n\nRun inFamous Setup again to finish the installation."
                .to_string()
        })?;
        let (mut exe, mut cwd, mut out, mut err) = (None, None, None, None);
        let mut args = Vec::new();
        let mut env = Vec::new();
        for line in txt.lines() {
            let line = line.trim_end();
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k {
                "exe" => exe = Some(resolve(&root, v)),
                "cwd" => cwd = Some(resolve(&root, v)),
                "arg" => args.push(resolve(&root, v)),
                "stdout" => out = Some(v.to_string()),
                "stderr" => err = Some(v.to_string()),
                "env" => {
                    if let Some((a, b)) = v.split_once('=') {
                        env.push((a.to_string(), b.to_string()));
                    }
                }
                _ => {}
            }
        }
        let exe = exe.ok_or("launch.txt names no game executable")?;
        let cwd = cwd.unwrap_or_else(|| root.clone());
        Ok(Self {
            root,
            exe,
            cwd,
            args,
            env,
            out,
            err,
            settings_only: false,
        })
    }

    /// `--settings-only --cwd <dir> --exe <exe>` (dev scripts).
    fn from_args(args: &[String]) -> Result<Self, String> {
        let get = |name: &str| {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
                .map(|v| PathBuf::from(v.trim_end_matches(['\\', '/'])))
        };
        let cwd = match get("--cwd") {
            Some(d) => d,
            None => std::env::current_dir().map_err(|e| e.to_string())?,
        };
        let exe = get("--exe").unwrap_or_default();
        let root = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| cwd.clone());
        Ok(Self {
            root,
            exe,
            cwd,
            args: Vec::new(),
            env: Vec::new(),
            out: None,
            err: None,
            settings_only: true,
        })
    }

    /// Where the exe-feature cache goes: the installer folder of an install, else next to the game's settings.
    fn cache_path(&self) -> PathBuf {
        if self.settings_only {
            self.cwd.join("launcher-features.txt")
        } else {
            self.root.join("installer").join("launcher-features.txt")
        }
    }

    fn env_value(&self, key: &str) -> Option<String> {
        self.env
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
            .or_else(|| std::env::var(key).ok())
    }

    /// `settings.ini` lives in the game's working folder (the in-game menu writes it there too).
    fn settings_path(&self) -> PathBuf {
        self.cwd.join("settings.ini")
    }

    fn start(&self) -> Result<(), String> {
        self.start_with_env(&[])
    }

    /// Start the game with extra launcher setting -> environment overrides (these win over launch.txt).
    fn start_with_env(&self, extra: &[(String, String)]) -> Result<(), String> {
        if !self.exe.is_file() {
            return Err(format!(
                "{} is missing.\n\nRun inFamous Setup again to rebuild the game.",
                self.exe.display()
            ));
        }
        let mut c = Command::new(&self.exe);
        c.args(&self.args)
            .current_dir(&self.cwd)
            .envs(self.env.iter().cloned())
            .envs(extra.iter().cloned())
            .stdin(Stdio::null());
        // The previous run's log is kept as <name>.prev.log (play.err.prev.log): a player who hits a problem
        // usually restarts the game before sending the log, and File::create would have emptied it.
        let open = |name: &Option<String>| -> Stdio {
            match name
                .as_deref()
                .map(|n| resolve(&self.cwd, n))
                .and_then(|p| {
                    if p.is_file() {
                        let prev = p.with_extension("prev.log");
                        let _ = std::fs::remove_file(&prev);
                        let _ = std::fs::rename(&p, &prev);
                    }
                    std::fs::File::create(p).ok()
                }) {
                Some(f) => Stdio::from(f),
                None => Stdio::null(),
            }
        };
        c.stdout(open(&self.out)).stderr(open(&self.err));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        c.spawn()
            .map_err(|e| format!("Could not start {}: {e}", self.exe.display()))?;
        Ok(())
    }
}

// ---- the settings (same table as the in-game menu: ps3recomp/libs/video/rsx_ui_overlay.c) -----

struct Row {
    key: &'static str,
    label: &'static str,
    #[allow(dead_code)] // kept with each row for documentation; the dialog has no tooltips
    hint: &'static str,
    vals: &'static [&'static str],
    names: &'static [&'static str],
    /// Shown when neither settings.ini nor the launcher sets the key (menu_init's built-in default).
    fallback: usize,
}

const DISPLAY: &[Row] = &[
    Row {
        key: "FULLSCREEN",
        label: "Display Mode",
        hint: "Also switchable in game with F11.",
        vals: &["0", "1"],
        names: &["Windowed", "Fullscreen"],
        fallback: 0,
    },
    Row {
        key: "RES_SCALE",
        label: "Resolution",
        hint: "Internal rendering resolution.",
        vals: &["1", "1.5", "2", "2.5", "3"],
        names: &["720p", "1080p", "1440p", "1800p", "2160p (4K)"],
        fallback: 0,
    },
    Row {
        key: "PRESENT_VSYNC",
        label: "V-Sync",
        hint: "Synchronise frames with the monitor's refresh rate.",
        vals: &["0", "1"],
        names: &["Off", "On"],
        fallback: 0,
    },
    Row {
        key: "UI_FPS_CAP",
        label: "Frame Rate Limit",
        hint: "Upper limit for the frame rate.",
        vals: &["0", "60", "50", "45", "40", "30"],
        names: &["Off", "60 FPS", "50 FPS", "45 FPS", "40 FPS", "30 FPS"],
        fallback: 0,
    },
];

const UPSCALER_BOTH: Row = Row {
    key: "UPSCALER",
    label: "Upscaling",
    hint: "NVIDIA DLSS needs an RTX graphics card; AMD FSR works on any modern GPU.",
    vals: &[
        "off",
        "dlaa",
        "dlss_quality",
        "dlss_balanced",
        "dlss_performance",
        "fsr_native",
        "fsr_quality",
        "fsr_balanced",
        "fsr_performance",
    ],
    names: &[
        "Off",
        "NVIDIA DLAA",
        "DLSS Quality",
        "DLSS Balanced",
        "DLSS Performance",
        "FSR Native AA",
        "FSR Quality",
        "FSR Balanced",
        "FSR Performance",
    ],
    fallback: 0,
};
const UPSCALER_DLSS: Row = Row {
    key: "UPSCALER",
    label: "Upscaling",
    hint: "NVIDIA DLSS needs an RTX graphics card.",
    vals: &[
        "off",
        "dlaa",
        "dlss_quality",
        "dlss_balanced",
        "dlss_performance",
    ],
    names: &[
        "Off",
        "NVIDIA DLAA",
        "DLSS Quality",
        "DLSS Balanced",
        "DLSS Performance",
    ],
    fallback: 0,
};
const UPSCALER_FSR: Row = Row {
    key: "UPSCALER",
    label: "Upscaling",
    hint: "AMD FidelityFX Super Resolution.",
    vals: &[
        "off",
        "fsr_native",
        "fsr_quality",
        "fsr_balanced",
        "fsr_performance",
    ],
    names: &[
        "Off",
        "FSR Native AA",
        "FSR Quality",
        "FSR Balanced",
        "FSR Performance",
    ],
    fallback: 0,
};
const FRAME_GEN: Row = Row {
    key: "FSR_FG",
    label: "Frame Generation",
    hint: "AMD FSR frame generation.",
    vals: &["0", "1"],
    names: &["Off", "On (FSR)"],
    fallback: 0,
};

const QUALITY: &[Row] = &[
    Row {
        key: "SHADOWS",
        label: "Shadows",
        hint: "",
        vals: &["1", "0"],
        names: &["On", "Off"],
        fallback: 0,
    },
    Row {
        key: "TEX_ANISO",
        label: "Texture Filter",
        hint: "",
        vals: &["-1", "0", "4", "8", "16"],
        names: &[
            "Game Default",
            "Bilinear",
            "Anisotropic 4x",
            "Anisotropic 8x",
            "Anisotropic 16x",
        ],
        fallback: 0,
    },
    Row {
        key: "TEX_MIPS",
        label: "Mipmaps",
        hint: "",
        vals: &["1", "0"],
        names: &["On", "Off"],
        fallback: 0,
    },
];

const PERFORMANCE: &[Row] = &[
    Row {
        key: "PERF_PRIORITY",
        label: "Main Job Priority Boost",
        hint: "Raises the main SPURS job worker (w9) to Above Normal priority. Auto enables it on 8-16 CPU-thread systems.",
        vals: &["auto", "on", "off"],
        names: &["Auto (Recommended)", "On", "Off"],
        fallback: 0,
    },
    Row {
        key: "PERF_DRAW_DISTANCE",
        label: "Object Draw Distance",
        hint: "Scales the game's draw-distance table (LOD_CLASS_SCALE). 150% is the default.",
        vals: &["1.0", "1.25", "1.5", "1.75", "2.0"],
        names: &["100% (Original)", "125%", "150% (Default)", "175%", "200%"],
        fallback: 2,
    },
    Row {
        key: "PERF_CAR_DISTANCE",
        label: "Parked Car Spawn Distance",
        hint: "Doubles the parking-spot spawn radius so parked cars appear and vanish farther away.",
        vals: &["1", "1.5", "2"],
        names: &["100% (Original)", "150%", "200% (Doubled)"],
        fallback: 0,
    },
    Row {
        key: "PERF_DEPTH_BLUR",
        label: "Distance Blur",
        hint: "The game's depth-of-field blur. Far uses the powered-area distance in blackout districts.",
        vals: &["1", "2", "0"],
        names: &["Game Default", "Far (No Blackout Shortening)", "Off"],
        fallback: 0,
    },
    Row {
        key: "PERF_BLUR_SMOOTH",
        label: "Smooth Blur Upsampling",
        hint: "Upsamples the distance blur smoothly instead of showing blocks at high resolution.",
        vals: &["1", "0"],
        names: &["On", "Off (Original)"],
        fallback: 0,
    },
];

const CONTROLS: &[Row] = &[
    Row {
        key: "KBM_GLYPHS",
        label: "Button Prompts",
        hint: "Automatic follows whichever device you used last.",
        vals: &["1", "0", "2"],
        names: &["Automatic", "Controller", "Keyboard & Mouse"],
        fallback: 0,
    },
    Row {
        key: "PAD_MOUSE_SPEED",
        label: "Mouse Speed",
        hint: "",
        vals: &["900", "650", "450", "325", "225"],
        names: &["1 (Slow)", "2", "3", "4", "5 (Fast)"],
        fallback: 2,
    },
];

const GAME: &[Row] = &[Row {
    key: "PS3_LANG",
    label: "Language",
    hint: "Dialogue, subtitles and HUD. Korean and Chinese are text only.",
    vals: &[
        "english",
        "british",
        "french",
        "german",
        "italian",
        "spanish",
        "dutch",
        "polish",
        "portuguese",
        "russian",
        "korean",
        "chinese_t",
    ],
    names: &[
        "English (US)",
        "English (UK)",
        "French",
        "German",
        "Italian",
        "Spanish",
        "Dutch",
        "Polish",
        "Portuguese",
        "Russian",
        "Korean (text)",
        "Chinese (text)",
    ],
    fallback: 0,
}];

/// Order the in-game menu writes the keys in.
const INI_ORDER: &[&str] = &[
    "FULLSCREEN",
    "PRESENT_VSYNC",
    "UI_FPS_CAP",
    "KBM_GLYPHS",
    "PAD_MOUSE_SPEED",
    "RES_SCALE",
    "SHADOWS",
    "TEX_ANISO",
    "TEX_MIPS",
    "UPSCALER",
    "FSR_FG",
    "PS3_LANG",
    "PERF_PRIORITY",
    "PERF_DRAW_DISTANCE",
    "PERF_CAR_DISTANCE",
    "PERF_DEPTH_BLUR",
    "PERF_BLUR_SMOOTH",
];

impl Row {
    fn find(&self, v: &str) -> Option<usize> {
        let v = v.trim();
        if v.is_empty() {
            return None;
        }
        self.vals.iter().position(|x| *x == v).or_else(|| {
            if self.key == "RES_SCALE" {
                let f: f64 = v.parse().ok()?;
                self.vals
                    .iter()
                    .position(|x| (x.parse::<f64>().unwrap_or(-9.0) - f).abs() < 0.01)
            } else {
                None
            }
        })
    }
}

// ---- which upscaler rows this build has --------------------------------------------------------

/// The DLSS / FSR rows only exist in a game built with those SDKs; their menu labels are then
/// compiled into the exe, so look for them. Cached per exe (size + modified time).
#[derive(Clone, Copy, Default)]
struct Features {
    dlss: bool,
    fsr: bool,
}

fn exe_stamp(exe: &Path) -> Option<String> {
    let m = std::fs::metadata(exe).ok()?;
    let t = m
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs();
    Some(format!("{} {}", m.len(), t))
}

fn scan_features(exe: &Path, cache: &Path) -> Features {
    let stamp = exe_stamp(exe);
    if let (Some(stamp), Ok(txt)) = (&stamp, std::fs::read_to_string(cache)) {
        let mut it = txt.lines();
        if it.next() == Some(stamp.as_str()) {
            let mut f = Features::default();
            for l in it {
                match l.trim() {
                    "dlss" => f.dlss = true,
                    "fsr" => f.fsr = true,
                    _ => {}
                }
            }
            return f;
        }
    }
    let mut f = Features::default();
    let needles: [&[u8]; 2] = [b"DLSS Quality\0", b"FSR Quality\0"];
    if let Ok(mut file) = std::fs::File::open(exe) {
        use std::io::Read;
        let keep = 16usize;
        let mut buf = vec![0u8; 8 << 20];
        let mut have = 0usize;
        loop {
            let n = match file.read(&mut buf[have..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            let end = have + n;
            let hay = &buf[..end];
            for (i, nd) in needles.iter().enumerate() {
                let hit = if i == 0 { &mut f.dlss } else { &mut f.fsr };
                if !*hit {
                    *hit = hay.windows(nd.len()).any(|w| w == *nd);
                }
            }
            if f.dlss && f.fsr {
                break;
            }
            let tail = end.min(keep);
            buf.copy_within(end - tail..end, 0);
            have = tail;
        }
        if let Some(stamp) = stamp {
            let mut t = stamp;
            if f.dlss {
                t.push_str("\ndlss");
            }
            if f.fsr {
                t.push_str("\nfsr");
            }
            t.push('\n');
            let _ = std::fs::write(cache, t);
        }
    }
    f
}

// ---- settings model (shared by the window and the tests) ----------------------------------------

/// The cached exe scan, if it matches the exe (instant); `None` means a scan is needed.
fn cached_features(exe: &Path, cache: &Path) -> Option<Features> {
    let stamp = exe_stamp(exe)?;
    let txt = std::fs::read_to_string(cache).ok()?;
    let mut it = txt.lines();
    if it.next() != Some(stamp.as_str()) {
        return None;
    }
    let mut f = Features::default();
    for l in it {
        match l.trim() {
            "dlss" => f.dlss = true,
            "fsr" => f.fsr = true,
            _ => {}
        }
    }
    Some(f)
}

struct State {
    launch: Launch,
    /// Values on disk in settings.ini (all keys, incl. ones the window doesn't show).
    ini: BTreeMap<String, String>,
    /// What the game would use right now for each shown key (index into the row's values).
    effective: BTreeMap<&'static str, usize>,
    cur: BTreeMap<&'static str, usize>,
    features: Option<Features>,
}

impl State {
    fn new(launch: Launch) -> Self {
        let ini = std::fs::read_to_string(launch.settings_path())
            .map(|t| {
                t.lines()
                    .filter(|l| !l.starts_with(';') && !l.starts_with('#'))
                    .filter_map(|l| l.split_once('='))
                    .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let features = cached_features(&launch.exe, &launch.cache_path());
        let mut s = Self {
            launch,
            ini,
            effective: BTreeMap::new(),
            cur: BTreeMap::new(),
            features,
        };
        s.sync_rows();
        s
    }

    fn set_features(&mut self, f: Features) {
        self.features = Some(f);
        self.sync_rows();
    }

    /// Groups of rows, in display order: Display, Graphics, Performance, Controls, Game.
    fn groups(&self) -> Vec<Vec<&'static Row>> {
        let mut gfx: Vec<&'static Row> = Vec::new();
        if let Some(f) = self.features {
            match (f.dlss, f.fsr) {
                (true, true) => gfx.push(&UPSCALER_BOTH),
                (true, false) => gfx.push(&UPSCALER_DLSS),
                (false, true) => gfx.push(&UPSCALER_FSR),
                _ => {}
            }
            if f.fsr {
                gfx.push(&FRAME_GEN);
            }
        }
        gfx.extend(QUALITY.iter());
        vec![
            DISPLAY.iter().collect(),
            gfx,
            PERFORMANCE.iter().collect(),
            CONTROLS.iter().collect(),
            GAME.iter().collect(),
        ]
    }

    fn all_rows(&self) -> Vec<&'static Row> {
        self.groups().into_iter().flatten().collect()
    }

    fn default_index(&self, r: &Row) -> usize {
        match r.key {
            "PERF_PRIORITY" => match self.launch.env_value("SPURS_PRIO_WIDS") {
                None => 0,
                Some(v) if v == "0" => 2,
                Some(_) => 1,
            },
            "PERF_DRAW_DISTANCE" => self
                .launch
                .env_value("LOD_CLASS_SCALE")
                .and_then(|v| r.find(&v))
                .unwrap_or(2),
            "PERF_CAR_DISTANCE" => self
                .launch
                .env_value("CAR_PARK_SCALE")
                .and_then(|v| r.find(&v))
                .unwrap_or(0),
            "PERF_DEPTH_BLUR" => self
                .launch
                .env_value("DEPTH_BLUR")
                .and_then(|v| r.find(&v))
                .unwrap_or(0),
            "PERF_BLUR_SMOOTH" => self
                .launch
                .env_value("DEPTH_BLUR_SMOOTH")
                .and_then(|v| r.find(&v))
                .unwrap_or(0),
            _ => self
                .launch
                .env_value(r.key)
                .and_then(|v| r.find(&v))
                .unwrap_or(r.fallback),
        }
    }

    fn sync_rows(&mut self) {
        for r in self.all_rows() {
            if self.effective.contains_key(r.key) {
                continue;
            }
            let k = self
                .ini
                .get(r.key)
                .and_then(|v| r.find(v))
                .unwrap_or_else(|| self.default_index(r));
            self.effective.insert(r.key, k);
            self.cur.insert(r.key, k);
        }
    }

    fn get(&self, r: &Row) -> usize {
        self.cur
            .get(r.key)
            .copied()
            .unwrap_or(r.fallback)
            .min(r.vals.len() - 1)
    }

    fn val(&self, r: &Row) -> &'static str {
        r.vals[self.get(r)]
    }

    fn find_row(&self, key: &str) -> Option<&'static Row> {
        self.all_rows().into_iter().find(|r| r.key == key)
    }

    fn display(&self, key: &str) -> &'static str {
        self.find_row(key)
            .map(|r| r.names[self.get(r)])
            .unwrap_or("")
    }

    fn set_value(&mut self, key: &str, value: &str) {
        if let Some(r) = self.find_row(key) {
            if let Some(i) = r.find(value) {
                self.cur.insert(r.key, i);
            }
        }
    }

    fn dirty(&self) -> bool {
        self.cur
            .iter()
            .any(|(k, v)| self.effective.get(k) != Some(v))
    }

    fn save(&mut self) -> Result<(), String> {
        let rows = self.all_rows();
        let mut vals = self.ini.clone();
        for (k, &i) in &self.cur {
            if let Some(r) = rows.iter().find(|r| r.key == *k) {
                vals.insert(k.to_string(), r.vals[i.min(r.vals.len() - 1)].to_string());
            }
        }
        let mut t = String::from(
            "; inFamous recomp settings (written by the in-game Settings menu or the launcher). Loaded at startup; overrides the launcher environment.\n",
        );
        for k in INI_ORDER {
            if let Some(v) = vals.get(*k) {
                t.push_str(&format!("{k}={v}\n"));
            }
        }
        for (k, v) in &vals {
            if !INI_ORDER.contains(&k.as_str()) {
                t.push_str(&format!("{k}={v}\n"));
            }
        }
        std::fs::write(self.launch.settings_path(), t)
            .map_err(|e| format!("Could not save settings.ini: {e}"))?;
        self.ini = vals;
        self.effective = self.cur.clone();
        Ok(())
    }

    fn restore_defaults(&mut self) {
        for r in self.all_rows() {
            let d = self.default_index(r);
            self.cur.insert(r.key, d);
        }
    }

    /// Launcher-only performance settings become environment overrides for the game process.
    fn launch_env(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for r in self.all_rows() {
            let value = self.val(r);
            match r.key {
                "PERF_PRIORITY" => match value {
                    "on" => out.push(("SPURS_PRIO_WIDS".into(), "9".into())),
                    "off" => out.push(("SPURS_PRIO_WIDS".into(), "0".into())),
                    _ => {}
                },
                "PERF_DRAW_DISTANCE" => out.push(("LOD_CLASS_SCALE".into(), value.into())),
                "PERF_CAR_DISTANCE" => out.push(("CAR_PARK_SCALE".into(), value.into())),
                "PERF_DEPTH_BLUR" => out.push(("DEPTH_BLUR".into(), value.into())),
                "PERF_BLUR_SMOOTH" => out.push(("DEPTH_BLUR_SMOOTH".into(), value.into())),
                _ => {}
            }
        }
        out
    }

    /// Play: save if needed, then start the game (or, `--settings-only`, just report success).
    fn play(&mut self) -> Result<(), String> {
        if self.dirty() {
            self.save()?;
        }
        if self.launch.settings_only {
            Ok(())
        } else {
            self.launch.start_with_env(&self.launch_env())
        }
    }
}

// ---- modern launcher UI (eframe / egui) --------------------------------------------------------

mod gui {
    use super::*;
    use eframe::egui::{
        self, Align, Align2, Color32, FontData, FontDefinitions, FontFamily, FontId, Frame, Layout,
        Margin, RichText, Rounding, ScrollArea, Stroke, TextStyle, Vec2,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver, TryRecvError};
    use std::sync::Arc;

    const BG: Color32 = Color32::from_rgb(10, 14, 21);
    const PANEL: Color32 = Color32::from_rgb(15, 21, 32);
    const CARD: Color32 = Color32::from_rgb(19, 27, 40);
    const INPUT: Color32 = Color32::from_rgb(12, 18, 28);
    const BORDER: Color32 = Color32::from_rgb(35, 48, 67);
    const TEXT: Color32 = Color32::from_rgb(232, 239, 249);
    const MUTED: Color32 = Color32::from_rgb(142, 158, 181);
    const DIM: Color32 = Color32::from_rgb(95, 111, 133);
    const ACCENT: Color32 = Color32::from_rgb(79, 156, 249);
    const ACCENT_SOFT: Color32 = Color32::from_rgb(28, 57, 96);
    const ACCENT_TEXT: Color32 = Color32::from_rgb(156, 207, 255);
    const GREEN: Color32 = Color32::from_rgb(52, 199, 123);
    const GREEN_TEXT: Color32 = Color32::from_rgb(6, 24, 16);
    const AMBER: Color32 = Color32::from_rgb(240, 180, 41);
    const RED: Color32 = Color32::from_rgb(239, 107, 107);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Page {
        Overview,
        Display,
        Graphics,
        Performance,
        Controls,
        Game,
        Files,
    }

    const PAGES: &[Page] = &[
        Page::Overview,
        Page::Display,
        Page::Graphics,
        Page::Performance,
        Page::Controls,
        Page::Game,
        Page::Files,
    ];

    impl Page {
        fn label(self) -> &'static str {
            match self {
                Page::Overview => "Overview",
                Page::Display => "Display",
                Page::Graphics => "Graphics",
                Page::Performance => "Performance",
                Page::Controls => "Controls",
                Page::Game => "Game",
                Page::Files => "Files & Logs",
            }
        }
        fn title(self) -> &'static str {
            match self {
                Page::Overview => "Overview",
                Page::Display => "Display",
                Page::Graphics => "Graphics",
                Page::Performance => "Performance",
                Page::Controls => "Controls",
                Page::Game => "Game",
                Page::Files => "Files & Logs",
            }
        }
        fn subtitle(self) -> &'static str {
            match self {
                Page::Overview => "Launch inFamous Reborn and switch between tuning presets.",
                Page::Display => "Window mode, internal resolution, frame pacing and frame rate limit.",
                Page::Graphics => "Upscaling, image quality and texture filtering.",
                Page::Performance => "CPU scheduling and world-detail options applied when the game starts.",
                Page::Controls => "Input prompts and mouse-look sensitivity.",
                Page::Game => "Language and regional game options.",
                Page::Files => "Open the game folder, settings file and logs.",
            }
        }
    }

    fn setup_fonts(ctx: &egui::Context) {
        let mut fonts = FontDefinitions::default();
        if let Ok(data) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
            fonts.font_data.insert("segoe".to_owned(), FontData::from_owned(data));
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "segoe".to_owned());
        }
        if let Ok(data) = std::fs::read(r"C:\Windows\Fonts\consola.ttf") {
            fonts.font_data.insert("consola".to_owned(), FontData::from_owned(data));
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "consola".to_owned());
        }
        ctx.set_fonts(fonts);
    }

    fn setup_style(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG;
        visuals.window_fill = CARD;
        visuals.extreme_bg_color = INPUT;
        visuals.faint_bg_color = CARD;
        visuals.widgets.noninteractive.bg_fill = CARD;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
        visuals.widgets.inactive.bg_fill = INPUT;
        visuals.widgets.inactive.weak_bg_fill = INPUT;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(25, 37, 54);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(25, 37, 54);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
        visuals.widgets.active.bg_fill = ACCENT_SOFT;
        visuals.widgets.active.weak_bg_fill = ACCENT_SOFT;
        visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
        visuals.widgets.open.bg_fill = Color32::from_rgb(25, 37, 54);
        visuals.selection.bg_fill = ACCENT_SOFT;
        visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
        visuals.hyperlink_color = ACCENT_TEXT;
        visuals.override_text_color = Some(TEXT);
        ctx.set_visuals(visuals);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = Vec2::new(10.0, 10.0);
        style.spacing.button_padding = Vec2::new(14.0, 7.0);
        style.spacing.combo_width = 220.0;
        style.text_styles.insert(TextStyle::Heading, FontId::proportional(24.0));
        style.text_styles.insert(TextStyle::Body, FontId::proportional(13.5));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(13.5));
        style.text_styles.insert(TextStyle::Small, FontId::proportional(11.5));
        ctx.set_style(style);
    }

    fn draw_logo(ui: &mut egui::Ui, size: f32) {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, Rounding::same(size * 0.24), Color32::from_rgb(18, 25, 38));
        p.rect_stroke(
            rect,
            Rounding::same(size * 0.24),
            Stroke::new(1.0_f32, BORDER),
        );
        let s = |x: f32, y: f32| {
            egui::pos2(
                rect.left() + x * size,
                rect.top() + y * size,
            )
        };
        let pts = vec![
            s(0.64, 0.10),
            s(0.30, 0.52),
            s(0.62, 0.48),
            s(0.36, 0.92),
        ];
        p.add(egui::Shape::convex_polygon(pts, ACCENT, Stroke::NONE));
    }

    fn dot(ui: &mut egui::Ui, color: Color32) {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 3.5, color);
    }

    fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
        Frame::none()
            .fill(CARD)
            .rounding(Rounding::same(12.0))
            .stroke(Stroke::new(1.0_f32, BORDER))
            .inner_margin(Margin::same(16.0))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                add(ui)
            })
            .inner
    }

    fn section_title(ui: &mut egui::Ui, title: &str, subtitle: &str) {
        ui.label(RichText::new(title).size(15.0).strong().color(TEXT));
        if !subtitle.is_empty() {
            ui.add_space(1.0);
            ui.label(RichText::new(subtitle).size(11.5).color(MUTED));
        }
        ui.add_space(8.0);
    }

    fn setting_row(ui: &mut egui::Ui, state: &mut State, row: &'static Row) -> bool {
        let old = state.get(row);
        let mut sel = old;
        Frame::none()
            .fill(INPUT)
            .rounding(Rounding::same(9.0))
            .stroke(Stroke::new(1.0_f32, BORDER))
            .inner_margin(Margin::symmetric(14.0, 10.0))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let left_w = (ui.available_width() - 250.0).max(160.0);
                    ui.vertical(|ui| {
                        ui.set_max_width(left_w);
                        ui.label(RichText::new(row.label).size(14.0).color(TEXT));
                        if !row.hint.is_empty() {
                            ui.add_space(2.0);
                            ui.label(RichText::new(row.hint).size(11.5).color(MUTED));
                        }
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        egui::ComboBox::from_id_salt(row.key)
                            .selected_text(RichText::new(row.names[sel]).color(TEXT))
                            .width(220.0)
                            .show_ui(ui, |ui| {
                                for (i, name) in row.names.iter().enumerate() {
                                    ui.selectable_value(&mut sel, i, *name);
                                }
                            });
                    });
                });
            });
        if sel != old {
            state.cur.insert(row.key, sel);
            true
        } else {
            false
        }
    }

    fn stat_card(ui: &mut egui::Ui, label: &str, value: &str) {
        Frame::none()
            .fill(INPUT)
            .rounding(Rounding::same(9.0))
            .stroke(Stroke::new(1.0_f32, BORDER))
            .inner_margin(Margin::symmetric(12.0, 10.0))
            .show(ui, |ui| {
                ui.set_min_width(120.0);
                ui.label(RichText::new(label.to_uppercase()).size(10.0).color(MUTED));
                ui.add_space(2.0);
                ui.label(RichText::new(value).size(15.0).strong().color(TEXT));
            });
    }

    fn apply_preset(state: &mut State, preset: &str) {
        let values: &[(&str, &str)] = match preset {
            "Performance" => &[
                ("RES_SCALE", "1"),
                ("SHADOWS", "0"),
                ("TEX_ANISO", "0"),
                ("TEX_MIPS", "0"),
                ("PERF_DRAW_DISTANCE", "1.0"),
                ("PERF_CAR_DISTANCE", "1"),
                ("PERF_DEPTH_BLUR", "0"),
                ("PERF_PRIORITY", "on"),
            ],
            "Quality" => &[
                ("RES_SCALE", "2"),
                ("SHADOWS", "1"),
                ("TEX_ANISO", "16"),
                ("TEX_MIPS", "1"),
                ("PERF_DRAW_DISTANCE", "1.75"),
                ("PERF_CAR_DISTANCE", "2"),
                ("PERF_DEPTH_BLUR", "2"),
                ("PERF_PRIORITY", "on"),
            ],
            _ => &[
                ("RES_SCALE", "1.5"),
                ("SHADOWS", "1"),
                ("TEX_ANISO", "-1"),
                ("TEX_MIPS", "1"),
                ("PERF_DRAW_DISTANCE", "1.5"),
                ("PERF_CAR_DISTANCE", "1"),
                ("PERF_DEPTH_BLUR", "1"),
                ("PERF_PRIORITY", "auto"),
            ],
        };
        for (k, v) in values {
            state.set_value(k, v);
        }
    }

    fn open_folder(path: &Path) {
        let _ = Command::new("explorer").arg(path).spawn();
    }

    fn open_text(path: &Path) {
        let _ = Command::new("notepad").arg(path).spawn();
    }

    struct LauncherApp {
        state: State,
        page: Page,
        status: String,
        status_ok: bool,
        error: Option<String>,
        features_rx: Option<Receiver<Features>>,
        played: Arc<AtomicBool>,
    }

    impl LauncherApp {
        fn new(cc: &eframe::CreationContext<'_>, mut state: State, played: Arc<AtomicBool>) -> Self {
            setup_fonts(&cc.egui_ctx);
            setup_style(&cc.egui_ctx);
            let features_rx = if state.features.is_none() {
                let (tx, rx) = mpsc::channel();
                let (exe, cache) = (state.launch.exe.clone(), state.launch.cache_path());
                std::thread::spawn(move || {
                    let f = scan_features(&exe, &cache);
                    let _ = tx.send(f);
                });
                Some(rx)
            } else {
                None
            };
            let _ = &mut state;
            Self {
                state,
                page: Page::Overview,
                status: "Ready".to_owned(),
                status_ok: true,
                error: None,
                features_rx,
                played,
            }
        }

        fn poll_features(&mut self) {
            if let Some(rx) = self.features_rx.take() {
                match rx.try_recv() {
                    Ok(f) => {
                        self.state.set_features(f);
                    }
                    Err(TryRecvError::Empty) => {
                        self.features_rx = Some(rx);
                    }
                    Err(TryRecvError::Disconnected) => {}
                }
            }
        }

        fn header(&mut self, ctx: &egui::Context) {
            egui::TopBottomPanel::top("header")
                .frame(
                    Frame::none()
                        .fill(BG)
                        .inner_margin(Margin::symmetric(24.0, 16.0)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        draw_logo(ui, 44.0);
                        ui.add_space(6.0);
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                ui.label(RichText::new("INFAMOUS").size(25.0).strong().color(TEXT));
                                ui.label(RichText::new("REBORN").size(25.0).strong().color(ACCENT));
                            });
                            ui.label(
                                RichText::new("PC LAUNCHER")
                                    .size(10.5)
                                    .color(ACCENT_TEXT)
                                    .extra_letter_spacing(1.5),
                            );
                        });
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.hyperlink_to(
                                RichText::new(REPO_TEXT).size(11.5).color(MUTED),
                                REPO_URL,
                            );
                            ui.label(RichText::new("Official project").size(11.0).color(DIM));
                        });
                    });
                });
        }

        fn sidebar(&mut self, ctx: &egui::Context) {
            egui::SidePanel::left("nav")
                .resizable(false)
                .exact_width(198.0)
                .frame(
                    Frame::none()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(12.0, 16.0))
                        .stroke(Stroke::new(1.0_f32, BORDER)),
                )
                .show(ctx, |ui| {
                    ui.label(RichText::new("SETTINGS").size(10.5).color(DIM).extra_letter_spacing(1.2));
                    ui.add_space(8.0);
                    for &page in PAGES {
                        let active = self.page == page;
                        let (fill, stroke, color) = if active {
                            (ACCENT_SOFT, Stroke::new(1.0_f32, ACCENT), TEXT)
                        } else {
                            (Color32::TRANSPARENT, Stroke::new(0.0_f32, Color32::TRANSPARENT), MUTED)
                        };
                        let text = if active {
                            RichText::new(page.label()).size(14.0).strong().color(color)
                        } else {
                            RichText::new(page.label()).size(14.0).color(color)
                        };
                        let resp = ui.add_sized(
                            Vec2::new(ui.available_width(), 38.0),
                            egui::Button::new(text)
                                .fill(fill)
                                .stroke(stroke)
                                .rounding(Rounding::same(9.0)),
                        );
                        if resp.clicked() {
                            self.page = page;
                        }
                        ui.add_space(3.0);
                    }

                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        card(ui, |ui| {
                            ui.horizontal(|ui| {
                                dot(ui, if self.state.launch.exe.is_file() { GREEN } else { RED });
                                ui.label(
                                    RichText::new(if self.state.launch.exe.is_file() {
                                        "Game ready"
                                    } else {
                                        "Game executable missing"
                                    })
                                    .size(12.5)
                                    .color(TEXT),
                                );
                            });
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new("Settings are stored in settings.ini")
                                    .size(11.0)
                                    .color(MUTED),
                            );
                        });
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("Changes apply the next time you press Play.")
                                .size(10.5)
                                .color(DIM),
                        );
                    });
                });
        }

        fn footer(&mut self, ctx: &egui::Context) {
            egui::TopBottomPanel::bottom("footer")
                .exact_height(64.0)
                .frame(
                    Frame::none()
                        .fill(PANEL)
                        .inner_margin(Margin::symmetric(20.0, 12.0))
                        .stroke(Stroke::new(1.0_f32, BORDER)),
                )
                .show(ctx, |ui| {
                    ui.horizontal_centered(|ui| {
                        let dirty = self.state.dirty();
                        let (col, msg) = if dirty {
                            (AMBER, "Unsaved changes".to_owned())
                        } else if self.status_ok {
                            (GREEN, self.status.clone())
                        } else {
                            (RED, self.status.clone())
                        };
                        dot(ui, col);
                        ui.label(RichText::new(msg).size(12.0).color(MUTED));

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let play = ui.add(
                                egui::Button::new(
                                    RichText::new("Play").size(15.5).strong().color(GREEN_TEXT),
                                )
                                .fill(GREEN)
                                .stroke(Stroke::new(0.0_f32, Color32::TRANSPARENT))
                                .rounding(Rounding::same(9.0))
                                .min_size(Vec2::new(132.0, 38.0)),
                            );
                            if play.clicked() {
                                match self.state.play() {
                                    Ok(()) => {
                                        self.played.store(true, Ordering::SeqCst);
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }
                                    Err(e) => {
                                        self.status = "Could not start the game".to_owned();
                                        self.status_ok = false;
                                        self.error = Some(e);
                                    }
                                }
                            }
                            let save = ui.add_enabled(
                                dirty,
                                egui::Button::new(RichText::new("Save").size(13.5).color(TEXT))
                                    .fill(INPUT)
                                    .stroke(Stroke::new(1.0_f32, BORDER))
                                    .rounding(Rounding::same(9.0))
                                    .min_size(Vec2::new(84.0, 38.0)),
                            );
                            if save.clicked() {
                                match self.state.save() {
                                    Ok(()) => {
                                        self.status = "Settings saved".to_owned();
                                        self.status_ok = true;
                                    }
                                    Err(e) => {
                                        self.status = "Could not save settings".to_owned();
                                        self.status_ok = false;
                                        self.error = Some(e);
                                    }
                                }
                            }
                            let restore = ui.add(
                                egui::Button::new(
                                    RichText::new("Restore Defaults").size(13.0).color(MUTED),
                                )
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::new(1.0_f32, BORDER))
                                .rounding(Rounding::same(9.0))
                                .min_size(Vec2::new(136.0, 38.0)),
                            );
                            if restore.clicked() {
                                self.state.restore_defaults();
                                self.status = "Defaults restored — press Save or Play".to_owned();
                                self.status_ok = true;
                            }
                        });
                    });
                });
        }

        fn overview_page(&mut self, ui: &mut egui::Ui) {
            card(ui, |ui| {
                ui.label(RichText::new("Ready to play").size(21.0).strong().color(TEXT));
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Tune the game here, then press Play. Display, Graphics, Controls and Game match the in-game Settings menu; Performance options are applied when the game starts.",
                    )
                    .size(12.5)
                    .color(MUTED),
                );
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    let mut play_clicked = false;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Play inFamous").size(15.0).strong().color(GREEN_TEXT),
                            )
                            .fill(GREEN)
                            .stroke(Stroke::new(0.0_f32, Color32::TRANSPARENT))
                            .rounding(Rounding::same(9.0))
                            .min_size(Vec2::new(170.0, 40.0)),
                        )
                        .clicked()
                    {
                        play_clicked = true;
                    }
                    if play_clicked {
                        match self.state.play() {
                            Ok(()) => {
                                self.played.store(true, Ordering::SeqCst);
                                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                            Err(e) => {
                                self.status = "Could not start the game".to_owned();
                                self.status_ok = false;
                                self.error = Some(e);
                            }
                        }
                    }
                    ui.label(
                        RichText::new("Saves your changes and starts the game with the selected options.")
                            .size(11.5)
                            .color(MUTED),
                    );
                });
            });
            ui.add_space(12.0);

            card(ui, |ui| {
                section_title(ui, "Current setup", "A quick look at the settings that affect performance the most.");
                let s = &self.state;
                let pairs = [
                    ("Resolution", s.display("RES_SCALE")),
                    ("Frame limit", s.display("UI_FPS_CAP")),
                    ("V-Sync", s.display("PRESENT_VSYNC")),
                    ("Shadows", s.display("SHADOWS")),
                    ("Draw distance", s.display("PERF_DRAW_DISTANCE")),
                    ("Priority boost", s.display("PERF_PRIORITY")),
                ];
                for chunk in pairs.chunks(3) {
                    ui.columns(3, |cols| {
                        for (i, (label, value)) in chunk.iter().enumerate() {
                            stat_card(&mut cols[i], label, value);
                        }
                    });
                    ui.add_space(4.0);
                }
            });
            ui.add_space(12.0);

            card(ui, |ui| {
                section_title(ui, "Quick presets", "Apply a starting point, then fine-tune any page before pressing Save or Play.");
                let mut chosen: Option<&'static str> = None;
                ui.columns(3, |cols| {
                    let presets: [(&str, &str); 3] = [
                        ("Performance", "720p, shadows off, shorter draw distance and blur off. Best frame rate."),
                        ("Balanced", "1080p with the default visual settings and the main-job priority boost on Auto."),
                        ("Quality", "1440p, 16x anisotropic filtering, 175% draw distance, farther parked cars and Far blur."),
                    ];
                    for (i, (name, desc)) in presets.iter().enumerate() {
                        Frame::none()
                            .fill(INPUT)
                            .rounding(Rounding::same(10.0))
                            .stroke(Stroke::new(1.0_f32, BORDER))
                            .inner_margin(Margin::same(12.0))
                            .show(&mut cols[i], |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(*name).size(14.5).strong().color(TEXT));
                                ui.add_space(3.0);
                                ui.label(RichText::new(*desc).size(11.5).color(MUTED));
                                ui.add_space(10.0);
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new("Apply").size(12.5).color(TEXT))
                                            .fill(ACCENT_SOFT)
                                            .stroke(Stroke::new(1.0_f32, ACCENT))
                                            .rounding(Rounding::same(8.0))
                                            .min_size(Vec2::new(ui.available_width(), 32.0)),
                                    )
                                    .clicked()
                                {
                                    chosen = Some(*name);
                                }
                            });
                    }
                });
                if let Some(name) = chosen {
                    apply_preset(&mut self.state, name);
                    self.status = format!("{name} preset applied — press Save or Play");
                    self.status_ok = true;
                }
            });
        }

        fn rows_page(&mut self, ui: &mut egui::Ui, group_index: usize) {
            let groups = self.state.groups();
            let rows = groups.get(group_index).cloned().unwrap_or_default();
            let mut changed = false;
            card(ui, |ui| {
                section_title(ui, self.page.title(), self.page.subtitle());
                for (i, row) in rows.iter().enumerate() {
                    if i > 0 {
                        ui.add_space(6.0);
                    }
                    changed |= setting_row(ui, &mut self.state, row);
                }
            });
            if changed {
                self.status = "Unsaved changes — press Save or Play".to_owned();
                self.status_ok = true;
            }
            if self.page == Page::Performance {
                ui.add_space(12.0);
                card(ui, |ui| {
                    ui.label(RichText::new("About these options").size(13.0).strong().color(TEXT));
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "• Main Job Priority Boost is a scheduling-only optimization: it raises the main SPURS job worker (w9) to Above Normal priority. It was measured at +5.8% FPS on a 12-thread CPU and is disabled automatically below 8 logical CPUs.\n• Object Draw Distance scales the game's draw-distance table. Very high values increase draw counts; 150% is the shipped default.\n• Parked Car Spawn Distance enlarges the parking-spot spawner region so cars appear and vanish farther from the camera.\n• Distance Blur controls the game's depth-of-field blur; Far keeps the powered-area distance in blackout districts, Off disables it.\n• Smooth Blur Upsampling replaces the blocky original blur with a smooth B-spline upsample.",
                        )
                        .size(11.5)
                        .color(MUTED),
                    );
                });
            }
        }

        fn files_page(&mut self, ui: &mut egui::Ui) {
            let root = self.state.launch.root.clone();
            let cwd = self.state.launch.cwd.clone();
            let settings = self.state.launch.settings_path();
            let exe = self.state.launch.exe.clone();
            let game_log = cwd.join("play.err.log");
            card(ui, |ui| {
                section_title(ui, "Game folder", "Open the installation folders and files used by the launcher.");
                ui.label(RichText::new(format!("Install folder: {}", root.display())).size(11.5).color(MUTED));
                ui.label(RichText::new(format!("Game working folder: {}", cwd.display())).size(11.5).color(MUTED));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Open install folder").clicked() {
                        open_folder(&root);
                    }
                    if ui.button("Open game folder").clicked() {
                        open_folder(&cwd);
                    }
                    if ui.button("Open game executable folder").clicked() {
                        if let Some(parent) = exe.parent() {
                            open_folder(parent);
                        }
                    }
                });
            });
            ui.add_space(12.0);
            card(ui, |ui| {
                section_title(ui, "Configuration & logs", "Settings are saved to settings.ini; the previous game log is kept as play.err.prev.log.");
                ui.label(RichText::new(settings.display().to_string()).size(11.5).color(MUTED));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Open settings.ini").clicked() {
                        if !settings.is_file() {
                            let _ = self.state.save();
                        }
                        open_text(&settings);
                    }
                    if ui.button("Open last game log").clicked() {
                        if game_log.is_file() {
                            open_text(&game_log);
                        }
                    }
                    if ui.button("Open settings folder").clicked() {
                        open_folder(&cwd);
                    }
                });
            });
            ui.add_space(12.0);
            card(ui, |ui| {
                section_title(ui, "Project", "inFamous Reborn is an unofficial native PC port; no game code or data is distributed.");
                ui.hyperlink_to(
                    RichText::new(REPO_URL).size(12.5).color(ACCENT_TEXT),
                    REPO_URL,
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("Launcher settings file: {}", settings.display()))
                        .size(11.0)
                        .color(DIM),
                );
            });
        }

        fn error_modal(&mut self, ctx: &egui::Context) {
            let Some(err) = self.error.clone() else {
                return;
            };
            let mut close = false;
            egui::Window::new("inFamous Reborn")
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.set_max_width(460.0);
                    ui.label(RichText::new(err).size(13.0).color(TEXT));
                    ui.add_space(12.0);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.button("OK").clicked() {
                            close = true;
                        }
                    });
                });
            if close {
                self.error = None;
            }
        }
    }

    impl eframe::App for LauncherApp {
        fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
            self.poll_features();
            self.header(ctx);
            self.sidebar(ctx);
            self.footer(ctx);
            egui::CentralPanel::default()
                .frame(
                    Frame::none()
                        .fill(BG)
                        .inner_margin(Margin::symmetric(24.0, 16.0)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(self.page.title()).size(21.0).strong().color(TEXT));
                    });
                    ui.add_space(2.0);
                    ui.label(RichText::new(self.page.subtitle()).size(12.0).color(MUTED));
                    ui.add_space(14.0);
                    ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| match self.page {
                            Page::Overview => self.overview_page(ui),
                            Page::Display => self.rows_page(ui, 0),
                            Page::Graphics => self.rows_page(ui, 1),
                            Page::Performance => self.rows_page(ui, 2),
                            Page::Controls => self.rows_page(ui, 3),
                            Page::Game => self.rows_page(ui, 4),
                            Page::Files => self.files_page(ui),
                        });
                });
            self.error_modal(ctx);
        }
    }

    /// Shows the launcher window. `played` is set when Play was pressed and the game started.
    pub fn run(state: State, played: Arc<AtomicBool>) -> Result<(), String> {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_title("inFamous Reborn - Launcher")
                .with_inner_size([980.0, 660.0])
                .with_min_inner_size([860.0, 560.0])
                .with_icon(Arc::new(egui::IconData {
                    rgba: icon_rgba(64),
                    width: 64,
                    height: 64,
                })),
            centered: true,
            vsync: true,
            ..Default::default()
        };
        eframe::run_native(
            "inFamous Reborn",
            options,
            Box::new(move |cc| Ok(Box::new(LauncherApp::new(cc, state, played)))),
        )
        .map_err(|e| format!("Could not open the launcher window: {e}"))
    }
}

/// The app icon (a zig-zag bolt on a dark rounded square), `n` x `n` RGBA.
#[cfg_attr(not(windows), allow(dead_code))]
fn icon_rgba(n: usize) -> Vec<u8> {
    let k = n as f32 / 64.0;
    let pts: Vec<(f32, f32)> = [(0.64, 0.10), (0.30, 0.52), (0.62, 0.48), (0.36, 0.92)]
        .iter()
        .map(|&(x, y)| (x * n as f32, y * n as f32))
        .collect();
    let dist = |px: f32, py: f32| -> f32 {
        pts.windows(2)
            .map(|w| {
                let ((ax, ay), (bx, by)) = (w[0], w[1]);
                let (dx, dy) = (bx - ax, by - ay);
                let t = (((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                ((px - ax - t * dx).powi(2) + (py - ay - t * dy).powi(2)).sqrt()
            })
            .fold(f32::MAX, f32::min)
    };
    let mut rgba = vec![0u8; n * n * 4];
    let (r, thick) = (12.0 * k, (5.0 * k).max(1.6));
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let (cx, cy) = (fx.clamp(r, n as f32 - r), fy.clamp(r, n as f32 - r));
            let inside_bg = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() <= r;
            let d = dist(fx, fy);
            let i = (y * n + x) * 4;
            if d < thick {
                let a = (thick - d).clamp(0.0, 1.0);
                let (r0, g0, b0) = (0x10 as f32, 0x13 as f32, 0x19 as f32);
                rgba[i] = (r0 + (0x4F as f32 - r0) * a) as u8;
                rgba[i + 1] = (g0 + (0x9C as f32 - g0) * a) as u8;
                rgba[i + 2] = (b0 + (0xF9 as f32 - b0) * a) as u8;
                rgba[i + 3] = 255;
            } else if inside_bg {
                rgba[i..i + 4].copy_from_slice(&[0x10, 0x13, 0x19, 255]);
            }
        }
    }
    rgba
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let loaded = if argv.iter().any(|a| a == "--settings-only") {
        Launch::from_args(&argv)
    } else {
        Launch::load()
    };
    let launch = match loaded {
        Ok(l) => l,
        Err(e) => {
            message(&e);
            std::process::exit(1);
        }
    };
    if !launch.settings_only && argv.iter().any(|a| a == "--play" || a == "-play") {
        if let Err(e) = launch.start() {
            message(&e);
            std::process::exit(1);
        }
        return;
    }
    let settings_only = launch.settings_only;
    let played = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let played_app = played.clone();
    #[cfg(windows)]
    let run = gui::run(State::new(launch), played_app);
    #[cfg(not(windows))]
    let run: Result<(), String> = {
        let mut s = State::new(launch);
        match s.play() {
            Ok(()) => {
                played_app.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            }
            Err(e) => Err(e),
        }
    };
    if let Err(e) = run {
        message(&e);
        std::process::exit(1);
    }
    if settings_only && !played.load(std::sync::atomic::Ordering::SeqCst) {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "infamous-launcher-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn test_launch(dir: &Path) -> Launch {
        let exe = dir.join("dummy.exe");
        std::fs::write(&exe, b"x").unwrap();
        let args = vec![
            "--settings-only".to_string(),
            "--cwd".to_string(),
            dir.display().to_string(),
            "--exe".to_string(),
            exe.display().to_string(),
        ];
        let mut l = Launch::from_args(&args).unwrap();
        l.env.clear();
        l
    }

    #[test]
    fn performance_defaults_and_roundtrip() {
        let d = temp_dir("roundtrip");
        std::fs::write(
            d.join("settings.ini"),
            "RES_SCALE=2\nPERF_PRIORITY=off\nCUSTOM_FOO=bar\n",
        )
        .unwrap();
        let mut s = State::new(test_launch(&d));
        assert_eq!(s.display("RES_SCALE"), "1440p");
        assert_eq!(s.display("PERF_PRIORITY"), "Off");
        // New PERF keys fall back to the shipped defaults when absent from settings.ini.
        assert_eq!(s.display("PERF_DRAW_DISTANCE"), "150% (Default)");
        assert_eq!(s.display("PERF_CAR_DISTANCE"), "100% (Original)");
        assert_eq!(s.display("PERF_DEPTH_BLUR"), "Game Default");
        assert_eq!(s.display("PERF_BLUR_SMOOTH"), "On");
        assert!(!s.dirty());

        s.set_value("PERF_PRIORITY", "on");
        s.set_value("PERF_DRAW_DISTANCE", "1.75");
        s.set_value("PERF_CAR_DISTANCE", "2");
        s.set_value("PERF_DEPTH_BLUR", "2");
        s.set_value("PERF_BLUR_SMOOTH", "0");
        s.set_value("RES_SCALE", "1.5");
        assert!(s.dirty());
        s.save().unwrap();

        let txt = std::fs::read_to_string(d.join("settings.ini")).unwrap();
        for line in [
            "RES_SCALE=1.5",
            "PERF_PRIORITY=on",
            "PERF_DRAW_DISTANCE=1.75",
            "PERF_CAR_DISTANCE=2",
            "PERF_DEPTH_BLUR=2",
            "PERF_BLUR_SMOOTH=0",
            "CUSTOM_FOO=bar",
        ] {
            assert!(txt.lines().any(|l| l == line), "missing {line} in:\n{txt}");
        }
        assert!(!s.dirty());

        let env = s.launch_env();
        let get = |k: &str| env.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
        assert_eq!(get("SPURS_PRIO_WIDS"), Some("9"));
        assert_eq!(get("LOD_CLASS_SCALE"), Some("1.75"));
        assert_eq!(get("CAR_PARK_SCALE"), Some("2"));
        assert_eq!(get("DEPTH_BLUR"), Some("2"));
        assert_eq!(get("DEPTH_BLUR_SMOOTH"), Some("0"));
    }

    #[test]
    fn priority_auto_and_off_env() {
        let d = temp_dir("priority");
        let mut s = State::new(test_launch(&d));
        assert_eq!(s.display("PERF_PRIORITY"), "Auto (Recommended)");
        assert!(!s.launch_env().iter().any(|(k, _)| k == "SPURS_PRIO_WIDS"));
        s.set_value("PERF_PRIORITY", "off");
        let env = s.launch_env();
        assert_eq!(
            env.iter().find(|(k, _)| k == "SPURS_PRIO_WIDS").map(|(_, v)| v.as_str()),
            Some("0")
        );
        s.set_value("PERF_PRIORITY", "on");
        let env = s.launch_env();
        assert_eq!(
            env.iter().find(|(k, _)| k == "SPURS_PRIO_WIDS").map(|(_, v)| v.as_str()),
            Some("9")
        );
    }
}
