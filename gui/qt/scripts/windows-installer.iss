#ifndef AppVersion
  #error AppVersion must be supplied by the build workflow
#endif
#ifndef SourceDir
  #error SourceDir must be supplied by the build workflow
#endif
#ifndef OutputDir
  #error OutputDir must be supplied by the build workflow
#endif
#ifndef OutputName
  #error OutputName must be supplied by the build workflow
#endif

#define AppDisplayName "Zeedle Qt"

[Setup]
AppId={{D453EF44-F8AA-477D-8E4A-5062B915477A}
AppName={#AppDisplayName}
AppVersion={#AppVersion}
AppPublisher=Zeedle
DefaultDirName={localappdata}\Programs\Zeedle
DefaultGroupName=Zeedle
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#AppDisplayName}
UninstallDisplayIcon={app}\zeedle-qt.exe
ArchitecturesInstallIn64BitMode=x64

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
Type: files; Name: "{autoprograms}\Zeedle.lnk"; Check: IsLegacyQtShortcut(ExpandConstant('{autoprograms}\Zeedle.lnk'))
Type: files; Name: "{autodesktop}\Zeedle.lnk"; Check: IsLegacyQtShortcut(ExpandConstant('{autodesktop}\Zeedle.lnk'))

[Icons]
Name: "{autoprograms}\{#AppDisplayName}"; Filename: "{app}\zeedle-qt.exe"
Name: "{autodesktop}\{#AppDisplayName}"; Filename: "{app}\zeedle-qt.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\zeedle-qt.exe"; Description: "Launch {#AppDisplayName}"; Flags: postinstall nowait skipifsilent

[Code]
function IsLegacyQtShortcut(Shortcut: String): Boolean;
var
  Shell, Link: Variant;
  Target: String;
begin
  Result := False;
  if not FileExists(Shortcut) then
    Exit;

  { Other Zeedle editions may use the same shortcut name. }
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(Shortcut);
    Target := Link.TargetPath;
    Result := CompareText(Target, ExpandConstant('{app}\zeedle-qt.exe')) = 0;
  except
    Log('Could not inspect shortcut: ' + Shortcut);
  end;
end;
