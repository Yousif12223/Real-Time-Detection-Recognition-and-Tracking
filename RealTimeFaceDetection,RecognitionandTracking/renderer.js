const { ipcRenderer } = require('electron');

document.getElementById('startButton').addEventListener('click', () => {
    console.log("Start button clicked");  // Debug: Check if this logs when the button is clicked
    ipcRenderer.send('start-face-recognition');
});