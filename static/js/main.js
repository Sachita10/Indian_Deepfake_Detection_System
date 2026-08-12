/**
 * INDIAN DEEPFAKE DETECTION SYSTEM
 * Frontend Interaction Logic
 */

document.addEventListener('DOMContentLoaded', () => {

    /* ============================================================
       DOM ELEMENTS (Null-checked before use)
       ============================================================ */
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const filePreview = document.getElementById('filePreview');
    const previewName = document.getElementById('previewName');
    const previewSize = document.getElementById('previewSize');
    const previewMedia = document.getElementById('previewMedia');
    const removeFileBtn = document.getElementById('removeFileBtn');
    
    const predictionForm = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitButton');
    const processingOverlay = document.getElementById('processingOverlay');
    const processingStatus = document.getElementById('processingStatus'); // We will add this ID
    
    const headerNav = document.getElementById('headerNav');
    const navToggle = document.querySelector('.nav-toggle');

    // Allowed extensions
    const allowedExtensions = ['jpg', 'jpeg', 'png', 'webp', 'bmp', 'mp4', 'mov', 'avi', 'mkv'];
    
    /* ============================================================
       MEDIA SELECTION STATE
       ============================================================ */
    const uploadState = {
        file: null,
        filename: "",
        mediaType: "",
        previewUrl: "",
        isExisting: false
    };

    const existingMediaPathEl = document.getElementById('existingMediaPath');
    const existingFilenameEl = document.getElementById('existingFilename');

    // On page load, check if media is already preserved from a previous analysis
    if (existingMediaPathEl && existingMediaPathEl.value.trim() !== "") {
        const mediaPath = existingMediaPathEl.value.trim();
        const filename = existingFilenameEl ? existingFilenameEl.value.trim() : "Uploaded Media";
        uploadState.isExisting = true;
        uploadState.filename = filename;
        uploadState.previewUrl = mediaPath.startsWith('/') ? mediaPath : '/' + mediaPath;

        if (submitBtn) submitBtn.disabled = false;
        if (uploadArea) uploadArea.classList.add('has-file');
        if (previewName) previewName.textContent = filename;
        if (previewSize) previewSize.textContent = "Uploaded Media";

        if (previewMedia) {
            previewMedia.innerHTML = '';
            const isVideo = mediaPath.match(/\.(mp4|mov|avi|mkv)$/i);
            if (isVideo) {
                const video = document.createElement('video');
                video.src = uploadState.previewUrl;
                video.controls = true;
                video.style.maxHeight = '240px';
                video.style.maxWidth = '100%';
                previewMedia.appendChild(video);
            } else {
                const img = document.createElement('img');
                img.src = uploadState.previewUrl;
                img.alt = 'File preview';
                img.style.maxHeight = '240px';
                img.style.maxWidth = '100%';
                img.style.cursor = 'zoom-in';
                img.addEventListener('click', (e) => {
                    e.stopPropagation();
                    openModal(img.src);
                });
                previewMedia.appendChild(img);
            }
        }
        if (filePreview) filePreview.classList.add('visible');
    } else if (submitBtn) {
        submitBtn.disabled = true;
    }

    /* ============================================================
       MODEL SELECTION DROPDOWN LOGIC
       ============================================================ */
    const architectureSelect = document.getElementById('architectureSelect');
    const modelSelect = document.getElementById('modelSelect');

    const modelOptionsMap = {
        efficientnet_b4: [
            { value: 'base', text: 'Base Model (FaceForensics++)' },
            { value: 'model1', text: 'Model 1 (FaceForensics++ → Uncompressed Images → Compression Images → HAV Fine-tuning)' },
            { value: 'model2', text: 'Model 2 (FaceForensics++ → Custom Uncompressed → HAV → Compression Images)' },
            { value: 'model3', text: 'Model 3 (FaceForensics++ → Custom Uncompressed → Custom Video Frames → HAV → Compression Images)' },
            { value: 'model4', text: 'Model 4 (FaceForensics++ → Custom Video Frames → HAV)' }
        ],
        xception: [
            { value: 'base', text: 'Base Model (FaceForensics++)' },
            { value: 'model1', text: 'Model 1 (FaceForensics++ → Uncompressed Images → Compression Images → HAV Fine-tuning)' },
            { value: 'model2', text: 'Model 2 (FaceForensics++ → Custom Uncompressed → HAV → Compression Images)' },
            { value: 'model3', text: 'Model 3 (FaceForensics++ → Custom Uncompressed → Custom Video Frames → HAV → Compression Images)' },
            { value: 'model4', text: 'Model 4 (FaceForensics++ → Custom Video Frames → HAV)' }
        ]
    };

    function updateModelDropdown(arch, preserveSelected = true) {
        if (!modelSelect) return;
        const currentSelected = preserveSelected ? modelSelect.value : 'model1';
        const options = modelOptionsMap[arch] || modelOptionsMap['efficientnet_b4'];
        
        modelSelect.innerHTML = '';
        options.forEach(opt => {
            const optionEl = document.createElement('option');
            optionEl.value = opt.value;
            optionEl.textContent = opt.text;
            if (opt.value === currentSelected) {
                optionEl.selected = true;
            }
            modelSelect.appendChild(optionEl);
        });
    }

    if (architectureSelect && modelSelect) {
        architectureSelect.addEventListener('change', (e) => {
            updateModelDropdown(e.target.value, true);
        });
    }

    /* ============================================================
       MOBILE NAVIGATION
       ============================================================ */
    if (navToggle && headerNav) {
        navToggle.addEventListener('click', (e) => {
            e.stopPropagation();
            const isOpen = headerNav.classList.toggle('nav-open');
            navToggle.setAttribute('aria-expanded', isOpen);
        });

        // Close when clicking a link
        const navLinks = headerNav.querySelectorAll('a');
        navLinks.forEach(link => {
            link.addEventListener('click', () => {
                headerNav.classList.remove('nav-open');
                navToggle.setAttribute('aria-expanded', 'false');
            });
        });

        // Close when clicking outside
        document.addEventListener('click', (e) => {
            if (headerNav.classList.contains('nav-open') && !headerNav.contains(e.target) && !navToggle.contains(e.target)) {
                headerNav.classList.remove('nav-open');
                navToggle.setAttribute('aria-expanded', 'false');
            }
        });
    }

    /* ============================================================
       FILE HANDLING
       ============================================================ */
    
    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        if(uploadArea) {
            uploadArea.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
            }, false);
        }
    });

    // Highlight drop zone
    ['dragenter', 'dragover'].forEach(eventName => {
        if(uploadArea) {
            uploadArea.addEventListener(eventName, () => uploadArea.classList.add('drag-active'), false);
        }
    });

    ['dragleave', 'drop'].forEach(eventName => {
        if(uploadArea) {
            uploadArea.addEventListener(eventName, () => uploadArea.classList.remove('drag-active'), false);
        }
    });

    // Handle dropped files
    if(uploadArea) {
        uploadArea.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files && files.length) {
                handleFiles(files);
            }
        }, false);
        
        // Handle click on upload area
        uploadArea.addEventListener('click', (e) => {
            if (e.target.closest('.file-label') || e.target === fileInput || e.target === removeFileBtn || e.target.closest('#filePreview')) {
                return;
            }
            if(fileInput) fileInput.click();
        });
    }

    if(fileInput) {
        fileInput.addEventListener('change', function() {
            handleFiles(this.files);
        });
    }

    // Keep track of current object URL to revoke later
    let currentObjectUrl = null;

    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        
        // Validate extension
        const ext = file.name.split('.').pop().toLowerCase();
        if (!allowedExtensions.includes(ext)) {
            alert('Unsupported file type. Please upload a supported image or video.');
            resetFileInput();
            return;
        }

        // Validate size (e.g. 50MB max)
        const sizeMB = file.size / (1024 * 1024);
        if (sizeMB > 50) {
            alert('File is too large. Maximum size is 50MB.');
            resetFileInput();
            return;
        }

        // Update state
        uploadState.file = file;
        uploadState.filename = file.name;
        uploadState.isExisting = false;
        if (existingMediaPathEl) existingMediaPathEl.value = '';
        if (existingFilenameEl) existingFilenameEl.value = '';

        // Update UI
        if(uploadArea) uploadArea.classList.add('has-file');
        
        // Update input files if from drag & drop
        if (fileInput && fileInput.files !== files) {
            try {
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(file);
                fileInput.files = dataTransfer.files;
            } catch (err) {
                // Fallback for older browsers
            }
        }

        if (submitBtn) {
            submitBtn.disabled = false; // Enable submit
        }

        showPreview(file, sizeMB);
    }

    function showPreview(file, sizeMB) {
        if (!filePreview) return;
        
        if (previewName) previewName.textContent = file.name;
        if (previewSize) previewSize.textContent = `${sizeMB.toFixed(2)} MB`;
        
        if (currentObjectUrl) {
            URL.revokeObjectURL(currentObjectUrl);
        }
        currentObjectUrl = URL.createObjectURL(file);
        
        if (previewMedia) {
            previewMedia.innerHTML = ''; // Clear previous
            
            if (file.type.startsWith('video/') || file.name.match(/\.(mp4|mov|avi|mkv)$/i)) {
                const video = document.createElement('video');
                video.src = currentObjectUrl;
                video.controls = true;
                video.style.maxHeight = '240px';
                video.style.maxWidth = '100%';
                previewMedia.appendChild(video);
            } else {
                const img = document.createElement('img');
                img.src = currentObjectUrl;
                img.alt = 'File preview';
                img.style.maxHeight = '240px';
                img.style.maxWidth = '100%';
                img.style.cursor = 'zoom-in';
                // Attach lightbox
                img.addEventListener('click', (e) => {
                    e.stopPropagation();
                    openModal(img.src);
                });
                previewMedia.appendChild(img);
            }
        }
        
        filePreview.classList.add('visible');
    }

    function resetFileInput() {
        uploadState.file = null;
        uploadState.filename = "";
        uploadState.isExisting = false;
        if (existingMediaPathEl) existingMediaPathEl.value = '';
        if (existingFilenameEl) existingFilenameEl.value = '';

        if(fileInput) fileInput.value = '';
        if(uploadArea) uploadArea.classList.remove('has-file');
        if(filePreview) {
            filePreview.classList.remove('visible');
        }
        if(previewMedia) {
            previewMedia.innerHTML = '';
        }
        if (currentObjectUrl) {
            URL.revokeObjectURL(currentObjectUrl);
            currentObjectUrl = null;
        }
        if (submitBtn) {
            submitBtn.disabled = true; // Disable submit
        }
    }

    if(removeFileBtn) {
        removeFileBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            resetFileInput();
        });
    }

    /* ============================================================
       FORM SUBMISSION
       ============================================================ */
    const processingMessages = [
        "Validating media...",
        "Detecting media type...",
        "Extracting facial information...",
        "Running model inference...",
        "Generating visual explanation...",
        "Preparing forensic report..."
    ];
    let msgInterval;

    if(predictionForm) {
        predictionForm.addEventListener('submit', (e) => {
            const hasNewFile = fileInput && fileInput.files && fileInput.files.length > 0;
            const hasExisting = (existingMediaPathEl && existingMediaPathEl.value.trim() !== "") || uploadState.isExisting;
            
            if (!hasNewFile && !hasExisting) {
                e.preventDefault();
                alert('Please select an image or video first.');
                return;
            }

            // Show processing overlay
            if(submitBtn) {
                submitBtn.disabled = true;
                submitBtn.innerHTML = `
                    <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="animate-spin" style="animation: spin 1s linear infinite;"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>
                    Processing...
                `;
            }
            if(processingOverlay) {
                processingOverlay.classList.add('active');
                
                // Start rotating messages
                if (processingStatus) {
                    let msgIdx = 0;
                    processingStatus.textContent = processingMessages[msgIdx];
                    msgInterval = setInterval(() => {
                        msgIdx = (msgIdx + 1) % processingMessages.length;
                        processingStatus.textContent = processingMessages[msgIdx];
                    }, 3000);
                }
            }
            // Do NOT e.preventDefault() so the form actually submits!
        });
    }

    /* ============================================================
       RESTORE STATE ON BACK (BFCache)
       ============================================================ */
    window.addEventListener('pageshow', (e) => {
        if (e.persisted) {
            if(submitBtn) {
                submitBtn.disabled = (fileInput && fileInput.files.length === 0);
                submitBtn.innerHTML = `
                    <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
                    Analyse Media
                `;
            }
            if(processingOverlay) {
                processingOverlay.classList.remove('active');
            }
            if (msgInterval) clearInterval(msgInterval);
        }
    });

    /* ============================================================
       CONFIDENCE BARS ANIMATION
       ============================================================ */
    const confidenceBars = document.querySelectorAll('.region-bar-fill, .confidence-bar-fill');
    if (confidenceBars.length > 0) {
        // Allow a small delay for CSS transition to trigger after load
        setTimeout(() => {
            confidenceBars.forEach(bar => {
                const targetWidth = bar.getAttribute('data-confidence');
                if (targetWidth !== null) {
                    let val = parseFloat(targetWidth);
                    if (isNaN(val)) val = 0;
                    val = Math.max(0, Math.min(100, val));
                    bar.style.width = val + '%';
                }
            });
        }, 100);
    }

    /* ============================================================
       EXPANDABLE SECTIONS
       ============================================================ */
    const expandBtns = document.querySelectorAll('.expand-btn');
    expandBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.preventDefault(); // Prevent form submit if it's inside a form accidentally
            const targetId = btn.getAttribute('data-target');
            if (targetId) {
                const target = document.getElementById(targetId);
                if (target) {
                    target.classList.toggle('expanded');
                    const isExpanded = target.classList.contains('expanded');
                    btn.setAttribute('aria-expanded', isExpanded);
                    // Optionally swap icon or text
                    const btnText = btn.querySelector('.btn-text');
                    if (btnText) {
                        btnText.textContent = isExpanded ? 'View Less' : 'View Details';
                    }
                }
            }
        });
    });

    /* ============================================================
       IMAGE LIGHTBOX (FOR VISUAL ANALYSIS)
       ============================================================ */
    // Create modal DOM structure safely
    let modal = document.querySelector('.modal-overlay');
    let modalImg;
    if (!modal) {
        modal = document.createElement('div');
        modal.className = 'modal-overlay';
        modal.innerHTML = `
            <button class="modal-close" aria-label="Close modal" type="button">×</button>
            <img src="" alt="Enlarged view">
        `;
        document.body.appendChild(modal);
    }
    modalImg = modal.querySelector('img');
    const closeBtn = modal.querySelector('.modal-close');

    function openModal(src) {
        if (!modal || !modalImg) return;
        modalImg.src = src;
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    const closeModal = () => {
        if (!modal) return;
        modal.classList.remove('active');
        document.body.style.overflow = '';
    };

    if (closeBtn) {
        closeBtn.addEventListener('click', closeModal);
    }
    
    if (modal) {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal();
        });
    }
    
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modal && modal.classList.contains('active')) closeModal();
    });

    const visualPanels = document.querySelectorAll('.visual-panel-body img, .gradcam-img');
    visualPanels.forEach(img => {
        img.style.cursor = 'zoom-in';
        img.addEventListener('click', (e) => {
            e.stopPropagation();
            openModal(img.src);
        });
    });

});