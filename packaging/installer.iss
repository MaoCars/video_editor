; Instalador de musicviz para Windows (Inno Setup 6).
;
; Empaqueta la carpeta dist\musicviz que genera `python packaging/build.py`. Se compila en CI con:
;   set MUSICVIZ_VERSION=0.2.1
;   ISCC packaging\installer.iss
; El resultado es dist\musicviz-<versión>-windows-x64-setup.exe.
;
; Instala para el usuario actual sin pedir permisos de administrador (se puede elegir "para todos" en el
; asistente), crea el acceso en el menú Inicio, opcionalmente uno en el escritorio, añade musicviz a
; "Abrir con" para los proyectos .yaml sin quitarle a nadie la asociación por defecto, y registra el
; desinstalador en "Aplicaciones instaladas". Instalar una versión nueva encima actualiza la anterior.

#define MyAppName "musicviz"
#define MyAppVersion GetEnv("MUSICVIZ_VERSION")
#if MyAppVersion == ""
  #define MyAppVersion "0.0.0"
#endif
#define MyAppExe "musicviz-gui.exe"

[Setup]
AppId={{3F2968CC-6740-4356-A1E2-7450927FFCBE}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppName}
AppPublisherURL=https://github.com/MaoCars/video_editor
AppUpdatesURL=https://github.com/MaoCars/video_editor/releases/latest
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename={#MyAppName}-{#MyAppVersion}-windows-x64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#MyAppExe}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
CloseApplications=yes

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Crear un acceso directo en el escritorio"; GroupDescription: "Accesos directos:"; Flags: unchecked
Name: "openwith"; Description: "Añadir musicviz a «Abrir con» para los proyectos .yaml"; GroupDescription: "Integración con Windows:"

[InstallDelete]
; Al actualizar, borrar las librerías de la versión anterior para que no queden archivos viejos mezclados
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\bin"

[Files]
Source: "..\dist\musicviz\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Comment: "Crear videos music visualizer"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.yaml\OpenWithProgids"; ValueType: string; ValueName: "musicviz.project"; ValueData: ""; Flags: uninsdeletevalue; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\.yml\OpenWithProgids"; ValueType: string; ValueName: "musicviz.project"; ValueData: ""; Flags: uninsdeletevalue; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\musicviz.project"; ValueType: string; ValueName: ""; ValueData: "Proyecto de musicviz"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\musicviz.project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExe},0"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\musicviz.project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExe}"" ""%1"""; Tasks: openwith

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "Abrir musicviz"; Flags: nowait postinstall skipifsilent
