# Zeedle licensing

The [root GPLv3 license](LICENSE) applies to repository material without a more specific license. Each crate below offers its original Zeedle source under MIT. Its local LICENSE takes precedence for that source. Third-party code, icons, fonts, libraries and tools keep their own terms.

| Crate | Original source | History |
| --- | --- | --- |
| zeedle-core | [MIT](crates/core/LICENSE) | [Changelog](core/CHANGELOG.md) |
| zeedle-slint | [MIT](crates/gui/slint/LICENSE) | [Changelog](crates/gui/slint/CHANGELOG.md) |
| zeedle-cpui | [MIT](crates/gui/cpui/LICENSE) | [Changelog](crates/gui/cpui/CHANGELOG.md) |
| zeedle-iced | [MIT](crates/gui/iced/LICENSE) | — |
| zeedle-gpui | [MIT](crates/gui/gpui/LICENSE) | [Changelog](crates/gui/gpui/CHANGELOG.md) |
| zeedle-egui | [MIT](crates/gui/egui/LICENSE) | — |
| zeedle-qt | [MIT](crates/gui/qt/LICENSE) | [Changelog](crates/gui/qt/CHANGELOG.md) |
| zeedle-rune | [MIT](crates/gui/rune/LICENSE) | [Changelog](crates/gui/rune/CHANGELOG.md) |
| zeedle-nsh | [MIT](crates/gui/nsh/LICENSE) | [Changelog](crates/gui/nsh/CHANGELOG.md) |

## Distributing the desktop applications

The Cargo license field describes the crate's own code. Distributors must also comply with the licenses of the components in their build.

- **Slint**. Zeedle uses the [GPLv3 option for Slint](https://slint.dev/pricing). Distribute the combined Slint application under GPLv3, retain the MIT notices and make the corresponding source available under the terms of the GPL. The standalone core has no Slint dependency.
- **Qt**. QtBridge 0.4.1 offers LGPL-3.0-only or commercial terms. Check the licenses of the individual Qt modules, plugins and bundled libraries. See [Qt's distribution guidance](https://www.qt.io/development/open-source-lgpl-obligations).
- **CPUI and GPUI**. CPUI 0.4.3 and GPUI Kit 1.1.0 use Apache-2.0. Retain applicable third-party licenses and notices.
- **Icons**. The [CPUI](crates/gui/cpui/src/assets/icons/LICENSE), [Rune](crates/gui/rune/assets/icons/LICENSE) and [NSH](crates/gui/nsh/ui/icons/LICENSE) icon sets carry their own notices.

This is a guide to license scope. Check the exact dependency versions and assets shipped with a build. Releases published before the crate licenses were added retain their original notices.
