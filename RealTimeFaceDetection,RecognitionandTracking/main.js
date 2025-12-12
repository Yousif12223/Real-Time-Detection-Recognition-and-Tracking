const { app, BrowserWindow, ipcMain } = require('electron');
const { PythonShell } = require('python-shell');

function createWindow() {
    const win = new BrowserWindow({
        width: 800,
        height: 600,
        webPreferences: {
            nodeIntegration: true,
            contextIsolation: false,
            enableRemoteModule: true
        }
    });

    win.loadFile('index.html');

    ipcMain.on('start-face-recognition', () => {
      console.log("IPC received start-face-recognition");
        let options = {
            mode: 'text',
            pythonPath: 'C:/Users/Eng.Mohammed Sanad/OneDrive/Desktop/Eclipse/python.exe', // Specify if Python is not in PATH
            pythonOptions: ['-u'], // unbuffered, real-time feedback
            scriptPath: 'C:/Users/Eng.Mohammed Sanad/OneDrive/Desktop/GUI', // Corrected path
            args: [] // Any arguments
        };

        PythonShell.run('face_recognition.py', options, function (err, results) {
            if (err) {
                console.error('Failed to start face recognition:', err);
                win.webContents.send('face-recognition-error', err.message);
            } else {
                console.log('Face recognition started successfully:', results);
                win.webContents.send('face-recognition-results', results);
            }
        });
    });
}

app.whenReady().then(createWindow);

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        app.quit();
    }
});

app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
    }
});