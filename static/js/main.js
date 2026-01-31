// Wait for the DOM to be fully loaded before running script
document.addEventListener("DOMContentLoaded", () => {
    
    // --- Get DOM Elements ---
    const video = document.getElementById('video-feed');
    const startWebcamBtn = document.getElementById('start-webcam');
    const captureImageBtn = document.getElementById('capture-image');
    const imageUpload = document.getElementById('image-upload');
    const canvas = document.getElementById('image-canvas');
    const ctx = canvas.getContext('2d');
    const predictBtn = document.getElementById('predict-button');
    const clearCanvasBtn = document.getElementById('clear-canvas');
    const predictionResult = document.getElementById('prediction-result');
    
    // --- Get Tab Elements ---
    const drawTab = document.getElementById('draw-tab');
    
    let stream = null; // To store the webcam stream

    // --- Drawing Variables ---
    let isDrawing = false;
    let lastX = 0;
    let lastY = 0;
    
    // --- Canvas Setup for Drawing ---
    ctx.lineWidth = 15;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'black'; 

    // --- Webcam Functions ---

    // Function to start the webcam
    async function startWebcam() {
        disableDrawing(); 

        try {
            if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                video.srcObject = stream;
                video.play();
                captureImageBtn.disabled = false;
                startWebcamBtn.disabled = true;
                startWebcamBtn.innerText = "Webcam Active";
            } else {
                alert("Your browser does not support webcam access.");
            }
        } catch (error) {
            console.error("Error accessing webcam:", error);
            alert("Could not access webcam.");
        }
    }

    // Function to stop the webcam
    function stopWebcam() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
            stream = null;
            captureImageBtn.disabled = true;
            startWebcamBtn.disabled = false;
            startWebcamBtn.innerText = "Start Webcam";
        }
        enableDrawing();
    }

    // --- Canvas & Image Functions ---

    // Function to draw an image (from webcam or upload) onto the canvas
    function drawImageToCanvas(imageSource) {
        // Clear previous drawing
        clearCanvas();
        
        // Draw the new image, scaling it to fit the 280x280 canvas
        ctx.drawImage(imageSource, 0, 0, canvas.width, canvas.height);
        
        // CRITICAL FIX: Enable the predict button
        predictBtn.disabled = false;
        disableDrawing(); // Disable drawing after an image is loaded
    }

    // Function to clear the canvas
    function clearCanvas() {
        ctx.fillStyle = 'white'; 
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        predictionResult.innerText = '-';
        predictBtn.disabled = true;
        imageUpload.value = null; 
        enableDrawing(); 
    }

    // --- Drawing Logic (Unchanged from previous fix) ---

    function getMousePos(canvas, evt) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: evt.clientX - rect.left,
            y: evt.clientY - rect.top
        };
    }

    function draw(e) {
        if (!isDrawing) return;
        
        const pos = getMousePos(canvas, e);
        
        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
        
        [lastX, lastY] = [pos.x, pos.y];
        
        predictBtn.disabled = false; 
    }

    function startDraw(e) {
        isDrawing = true;
        const pos = getMousePos(canvas, e);
        [lastX, lastY] = [pos.x, pos.y];
        // Start with a dot
        ctx.beginPath();
        ctx.arc(lastX, lastY, ctx.lineWidth / 2, 0, Math.PI * 2);
        ctx.fill();
        predictBtn.disabled = false;
    }

    function stopDraw() {
        isDrawing = false;
    }

    function enableDrawing() {
        // Check if the canvas is currently visible in the DOM (i.e., Draw tab is active)
        const currentTabId = document.querySelector('#inputTabContent .tab-pane.show.active').id;
        if (currentTabId === 'draw-pane') {
             canvas.addEventListener('mousedown', startDraw);
             canvas.addEventListener('mousemove', draw);
             canvas.addEventListener('mouseup', stopDraw);
             canvas.addEventListener('mouseout', stopDraw);
             // Mobile support
             canvas.addEventListener('touchstart', (e) => {
                 e.preventDefault();
                 startDraw(e.touches[0]);
             });
             canvas.addEventListener('touchmove', (e) => {
                 e.preventDefault();
                 draw(e.touches[0]);
             });
             canvas.addEventListener('touchend', stopDraw);
        }
    }

    function disableDrawing() {
        canvas.removeEventListener('mousedown', startDraw);
        canvas.removeEventListener('mousemove', draw);
        canvas.removeEventListener('mouseup', stopDraw);
        canvas.removeEventListener('mouseout', stopDraw);
        canvas.removeEventListener('touchstart', startDraw);
        canvas.removeEventListener('touchmove', draw);
        canvas.removeEventListener('touchend', stopDraw);
    }
    
    // --- Prediction Function (Unchanged) ---

    async function getPrediction() {
        if (predictBtn.disabled) return;
        // ... (Prediction logic remains the same)
        const imageDataUrl = canvas.toDataURL('image/png');
        
        predictionResult.innerText = '...';
        predictBtn.disabled = true;

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ image: imageDataUrl }),
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            predictionResult.innerText = data.prediction;

        } catch (error) {
            console.error("Prediction error:", error);
            predictionResult.innerText = 'Err';
            alert(`An error occurred while getting the prediction: ${error.message}`);
        } finally {
            predictBtn.disabled = false;
        }
    }


    // --- Event Listeners ---

    // Start Webcam
    if (startWebcamBtn) {
        startWebcamBtn.addEventListener('click', startWebcam);
    }

    // Capture from Webcam
    if (captureImageBtn) {
        captureImageBtn.addEventListener('click', () => {
            if (stream) {
                drawImageToCanvas(video);
                stopWebcam();
                // FIX: Switch to Draw tab after capture
                if (drawTab && typeof bootstrap !== 'undefined' && bootstrap.Tab) {
                    bootstrap.Tab.getOrCreateInstance(drawTab).show();
                }
            }
        });
    }

    // Handle File Upload (FIXED)
    if (imageUpload) {
        imageUpload.addEventListener('change', (event) => {
            const file = event.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    const img = new Image();
                    img.onload = () => {
                        drawImageToCanvas(img);
                        
                        // FIX: Switch to the 'Draw Digit' tab after loading the image
                        if (drawTab && typeof bootstrap !== 'undefined' && bootstrap.Tab) {
                            bootstrap.Tab.getOrCreateInstance(drawTab).show();
                        }
                    };
                    img.src = e.target.result;
                };
                reader.readAsDataURL(file);
                stopWebcam();
            }
        });
    }
    
    // Predict Button
    if (predictBtn) {
        predictBtn.addEventListener('click', getPrediction);
    }
    
    // Clear Canvas Button
    if (clearCanvasBtn) {
        clearCanvasBtn.addEventListener('click', clearCanvas);
    }
    
    // Listen for tab changes to re-enable/disable drawing
    document.getElementById('inputTab').addEventListener('shown.bs.tab', (e) => {
        if (e.target.id === 'draw-tab') {
            enableDrawing();
        } else {
            disableDrawing();
            stopWebcam(); // Safety stop for webcam
        }
        // Ensure predict button is disabled when not in the Draw tab
        if (e.target.id !== 'draw-tab') {
            predictBtn.disabled = true;
        }
    });

    // Make sure to stop the webcam if the user navigates away
    window.addEventListener('beforeunload', stopWebcam);

    // Initial state
    clearCanvas(); // Calls enableDrawing()
});