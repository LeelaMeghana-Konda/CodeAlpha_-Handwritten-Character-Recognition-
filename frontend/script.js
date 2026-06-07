const canvas = document.getElementById('drawing-canvas');
const ctx = canvas.getContext('2d');
const predictionDisplay = document.getElementById('prediction-display');
const confidenceBar = document.getElementById('confidence-bar');
const confidenceText = document.getElementById('confidence-text');
const loader = document.getElementById('loader');

let isDrawing = false;
let currentMode = 'mnist';

// Initialize Canvas
ctx.lineWidth = 20;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';
ctx.strokeStyle = 'white';
ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);

// Drawing Events
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseleave', stopDrawing);

// Touch Support
canvas.addEventListener('touchstart', (e) => { e.preventDefault(); startDrawing(e.touches[0]); });
canvas.addEventListener('touchmove', (e) => { e.preventDefault(); draw(e.touches[0]); });
canvas.addEventListener('touchend', stopDrawing);

function startDrawing(e) {
    isDrawing = true;
    const { x, y } = getMousePos(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
}

function draw(e) {
    if (!isDrawing) return;
    const { x, y } = getMousePos(e);
    ctx.lineTo(x, y);
    ctx.stroke();
}

function stopDrawing() {
    isDrawing = false;
}

function getMousePos(e) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
    };
}

function clearCanvas() {
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    predictionDisplay.innerText = '?';
    confidenceBar.style.width = '0%';
    confidenceText.innerText = '0%';
}

function setMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.mode-btn').forEach(btn => {
        btn.classList.toggle('active', btn.innerText.toLowerCase().includes(mode));
    });
    clearCanvas();
}

async function predictDrawing() {
    const image = canvas.toDataURL('image/png');
    
    // Show loading state
    loader.style.display = 'block';
    predictionDisplay.style.opacity = '0.3';
    
    try {
        const response = await fetch('http://localhost:5000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image: image,
                type: currentMode
            })
        });
        
        const result = await response.json();
        
        if (result.error) {
            alert(result.error);
            return;
        }
        
        // Update UI
        predictionDisplay.innerText = result.label;
        const confidence = (result.confidence * 100).toFixed(1);
        confidenceBar.style.width = `${confidence}%`;
        confidenceText.innerText = `${confidence}%`;
        
    } catch (err) {
        console.error('Error:', err);
        alert('Failed to connect to recognition server. Make sure the backend is running.');
    } finally {
        loader.style.display = 'none';
        predictionDisplay.style.opacity = '1';
    }
}
