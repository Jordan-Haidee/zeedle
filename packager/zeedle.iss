[Setup]
#if Gui == "qt"
AppId={{D453EF44-F8AA-477D-8E4A-5062B915477A}
#else
AppId=dev.zeedle.{#Gui}
#endif
AppName={#Product}
AppVersion={#Version}
VersionInfoVersion={#Version}.0
AppPublisher=Jordan Haidee
AppPublisherURL=https://github.com/Jordan-Haidee/zeedle
DefaultDirName={localappdata}\Programs\{#Product}
DefaultGroupName={#Product}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed={#Allowed}
ArchitecturesInstallIn64BitMode={#Allowed}
SetupIconFile={#Payload}\zeedle.ico
UninstallDisplayIcon={app}\zeedle.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; AppUserModelID: "dev.zeedle.{#Gui}"; IconFilename: "{app}\zeedle.ico"
Name: "{autodesktop}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; AppUserModelID: "dev.zeedle.{#Gui}"; IconFilename: "{app}\zeedle.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; Description: "Launch {#Product}"; Flags: postinstall nowait skipifsilent
