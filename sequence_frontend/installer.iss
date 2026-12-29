#ifndef MyAppName
  #define MyAppName "Sequence Detection"
#endif
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#ifndef MyAppPublisher
  #define MyAppPublisher "Sequence-Detection"
#endif
#ifndef MyAppURL
  #define MyAppURL "https://github.com/sequence-detection/sequence-detection"
#endif
#ifndef MyAppExeName
  #define MyAppExeName "sequence-detection.exe"
#endif
#ifndef MyOutputBase
  #define MyOutputBase "Sequence-Detection-windows-x64-cuda-setup"
#endif

[Setup]
AppId={{D3A58E89-B41F-4DC7-817B-67E95C5C29C1}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\Sequence-Detection
DisableProgramGroupPage=yes
OutputBaseFilename={#MyOutputBase}
OutputDir=dist_app
Compression=lzma2/fast
SolidCompression=yes
DiskSpanning=yes
DiskSliceSize=max
WizardStyle=modern
SetupIconFile=public\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
PrivilegesRequired=lowest
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist_app\win-unpacked\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
