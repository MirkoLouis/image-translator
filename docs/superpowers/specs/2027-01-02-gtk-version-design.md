# GTK version design

Date: 2027-01-02. Status: approved by the author on 2027-01-02.

## Intent

People on GNOME and similar desktops should get an app that looks and behaves like their other
apps. The Qt version stays and keeps all its features.

**Success:** release 1.0.0 offers two AppImages, one drawn with Qt and one drawn with GTK. Someone on
GNOME downloads the GTK one, and translates an image without noticing anything foreign.

## Goals

1. A GTK 4 and libadwaita window with every feature of the Qt window.
2. A GTK AppImage for Ubuntu 24.04 and newer, built and checked by GitHub Actions.
3. The same translated image from both versions.
4. Release 1.0.0 with both packages.

**Non-goals:** Flatpak, Flathub, new translation features, GTK on Windows, GPU support in packages,
overriding a user's own GTK theme.

**Failure even if it works:** a package that contains both toolkits; a feature that only one version
has; a Qt package that got worse because of the GTK one.

## Decisions by the author

| Topic | Decision |
|---|---|
| Packages | Two: one drawn with Qt, one drawn with GTK |
| Format | AppImage only |
| Release | 1.0.0 waits for both |
| Oldest system | GTK: Ubuntu 24.04. Qt: still Ubuntu 22.04 |
| English text | One shared painter for both versions |
| Window | GNOME layout: main actions in the header bar, the rest in a menu |

## Approaches considered

- **Two thin windows over shared code (chosen).** Each version has only its own window. A fix to jobs,
  saving, messages or text is made once. The Qt version changes too, so it is tested again.
- **A separate GTK app.** The Qt version stays untouched, but every later change is made twice and the
  text in saved images can differ.
- **Styling the Qt version like GNOME.** Least work, but the dialogs, menus and behavior stay Qt's, which
  misses the intent.

## Constraints found

- PyGObject needs GLib 2.80 or newer, which Ubuntu 24.04 has and 22.04 does not. It has no ready-made
  Linux build on PyPI, so it is compiled.
- Ubuntu 24.04 has GTK 4.14 and libadwaita 1.5. Widgets and functions added later can't be used.
- GTK 4 has no counterpart to Qt's offscreen mode: it always needs a display.
- The header bar is part of the app's own window. It also shows on window managers without title bars,
  such as Hyprland.
- GTK 4 loads a user's `~/.config/gtk-4.0/gtk.css`. A custom theme, such as the author's Dracula, also
  changes this app. That is the user's choice and is respected.

## Design

### Window

```
┌────────────────────────────────────────────────────────────────┐
│ [Open] [Paste]      ( Screenshot | Manga )      [Save ▾] [☰] × │
├───────────────────────────────┬────────────────────────────────┤
│           Original            │           Translated           │
├───────────────────────────────┴────────────────────────────────┤
│ Status                                                         │
└────────────────────────────────────────────────────────────────┘
```

- **Save ▾** saves beside the original; its menu holds "Save as…".
- **☰** holds Language, Reader, Translator, Device, "Show translated only", "Show log" and "About".
- The type starts unselected and the language must be chosen, as in the Qt version. Until both are set,
  the status line says so and Open and Paste are disabled.
- The log opens below the images. The status stays visible as a line, because it reports progress.
- Same as Qt: paste, drag and drop, linked zoom and position, text on hover, keyboard shortcuts,
  keyboard focus order, accessible names, and Ctrl+C in the terminal.
- File dialogs, dark mode and the question before replacing a file come from GTK and libadwaita.

### Shared code

| Part | Today | After |
|---|---|---|
| Text painter | `overlay.py`, with Qt | `overlay.py`, with Pillow |
| Job queue | `ui/worker.py`, a Qt thread | a module without a toolkit; each window passes in how to return to its own thread |
| Window state, messages, saving rules | inside `ui/main_window.py` | a module without a toolkit, used by both windows |
| Qt window | `ui/` | `ui/qt/` |
| GTK window | none | `ui/gtk/` |
| Start-up and `--check` | `app.py` and `self_check.py`, with Qt | shared steps; each version adds its own window step |
| Command-line tool | `cli.py`, with Qt only for the text | no toolkit |

Only `ui/qt/` may import PySide6 and only `ui/gtk/` may import `gi`. A test enforces this.

### Text painter

- Pillow paints with Noto Sans, which both packages include under its Open Font License. Today the
  font comes from the system and can be missing.
- Qt silently takes missing characters from other fonts, and Pillow does not. The app therefore also
  includes Noto fonts for symbols (♥, ♪, ★) and Japanese, and uses them for the characters that Noto
  Sans lacks.
- Fitting rules, colors, sizes and clipping stay as they are. Line breaks may move slightly.

### Untrusted input

Pasted and dropped data is read as encoded bytes, with a size limit, and decoded by the existing loader
with its pixel limit. GTK never decodes it. Web links are not opened. File and model names are never
read as markup.

This is a local app for one user, without accounts, roles or network services, so access control does
not apply.

### Running from source

- `uv run image-translator` stays the one command for the Qt version, GPU included.
- PySide6 moves to a default dependency group `qt`, so that the GTK package can leave it out.
- PyGObject goes into a group `gtk` that is not a default, because compiling it needs GTK's development
  packages. The command is `uv run --group gtk image-translator-gtk`.

### Packages

- Files: `Image-Translator-Qt-1.0.0-x86_64.AppImage` and `Image-Translator-GTK-1.0.0-x86_64.AppImage`.
- Each has its own application ID and menu name, so both can be installed side by side. They share the
  model folder.
- The release workflow builds Qt on Ubuntu 22.04 and GTK on 24.04, at the same time. The draft release
  is created only when both pass.
- Each package is checked on its oldest system and on Ubuntu 26.04. `--check` runs the same five steps;
  for GTK the window step needs a display and fails with a clear message without one. GitHub Actions
  provides a virtual display.
- The package test rejects PySide6 in the GTK package and GTK's Python bindings in the Qt package.
- The license collection covers GTK, libadwaita, their libraries, the icons and the fonts.

## Verification

- Existing tests stay. Tests for shared behavior move with the code; they are not loosened.
- One set of feature tests runs against both windows, so that a missing feature fails.
- GTK tests run in CI on Ubuntu 24.04 with a virtual display.
- The author checks by eye: the Qt version with the new text painter, the GTK window on Hyprland, and both
  finished AppImages. The author's desktop has a Dracula theme, so a second look uses the standard theme.

## Increments

Each is one pull request and leaves the app working.

1. Shared text painter.
2. Shared job queue and window state; the Qt window uses them.
3. GTK window, run from source.
4. GTK package, both packages in the release workflow, README with screenshots and a short guide on
   which one to choose.

Then release 1.0.0.

## Risks

- **Graphics drivers:** GTK 4 draws with the system's OpenGL or Vulkan, which can fail with some NVIDIA
  setups. It is tested on the author's RTX 3050 Ti, and the README names GTK's software drawing as
  a fallback.
- **Files loaded at run time:** PyInstaller can miss GTK's icons, schemas or type data. The package check on
  a system without GTK finds this.
- **Themes:** a custom GTK theme can make parts of the window look wrong, and the app can't fix that.

## Left to the builder

Names of modules and classes, exact font files, spacing and icons, and how the menu groups its entries.
