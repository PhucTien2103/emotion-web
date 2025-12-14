// Global variables
let selectedFile = null;
let testImagesList = []; // Danh sách file trong uploads/test

// DOM Elements
const imageInput = document.getElementById('imageInput');
const uploadArea = document.getElementById('uploadArea');
const uploadBox = document.getElementById('uploadBox');
const imagePreview = document.getElementById('imagePreview');
const previewImage = document.getElementById('previewImage');
const removeImageBtn = document.getElementById('removeImage');
const resultsSection = document.getElementById('resultsSection');
const errorSection = document.getElementById('errorSection');
const errorMessage = document.getElementById('errorMessage');
const loadingSection = document.getElementById('loadingSection');
const loadingDetail = document.getElementById('loadingDetail');
const modelsGrid = document.getElementById('modelsGrid');
const bestModelCard = document.getElementById('bestModelCard');
const bestModelName = document.getElementById('bestModelName');
const bestEmotion = document.getElementById('bestEmotion');
const bestConfidence = document.getElementById('bestConfidence');
const bestConfidenceStat = document.getElementById('bestConfidenceStat');
const bestScoreStat = document.getElementById('bestScoreStat');
const bestAgreementStat = document.getElementById('bestAgreementStat');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
  setupEventListeners();
  loadTestImagesList();
});

// Load danh sách file trong uploads/test
async function loadTestImagesList() {
  try {
    const response = await fetch('/api/test-images');
    const data = await response.json();
    if (data.success) {
      testImagesList = data.images.map((img) => img.filename.toLowerCase());
      console.log(`Đã tải ${testImagesList.length} file ảnh từ thư mục test`);
    }
  } catch (error) {
    console.error('Lỗi khi tải danh sách file test:', error);
  }
}

// Setup event listeners
function setupEventListeners() {
  // File input change
  imageInput.addEventListener('change', handleFileSelect);

  // Upload area click
  uploadArea.addEventListener('click', () => imageInput.click());

  // Drag and drop
  uploadBox.addEventListener('dragover', handleDragOver);
  uploadBox.addEventListener('dragleave', handleDragLeave);
  uploadBox.addEventListener('drop', handleDrop);

  // Remove image
  removeImageBtn.addEventListener('click', removeImage);
}

// Handle file select
function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) {
    processFile(file);
  }
}

// Handle drag over
function handleDragOver(e) {
  e.preventDefault();
  uploadBox.classList.add('dragover');
}

// Handle drag leave
function handleDragLeave(e) {
  e.preventDefault();
  uploadBox.classList.remove('dragover');
}

// Handle drop
function handleDrop(e) {
  e.preventDefault();
  uploadBox.classList.remove('dragover');

  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) {
    processFile(file);
  } else {
    showError('Vui lòng chọn file ảnh hợp lệ');
  }
}

// Process selected file
function processFile(file) {
  // Validate file size (16MB)
  if (file.size > 16 * 1024 * 1024) {
    showError('File quá lớn. Vui lòng chọn file nhỏ hơn 16MB');
    return;
  }

  // Kiểm tra file có trong thư mục test không
  const filename = file.name.toLowerCase();
  if (testImagesList.length > 0 && !testImagesList.includes(filename)) {
    showError(
      `File "${file.name}" không tồn tại trong thư mục uploads/test. Vui lòng chọn ảnh từ thư mục test.`
    );
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    uploadArea.style.display = 'none';
    imagePreview.style.display = 'block';

    // Tự động predict khi upload ảnh
    handlePredictAll();
  };
  reader.readAsDataURL(file);
}

// Remove image
function removeImage() {
  selectedFile = null;
  imageInput.value = '';
  uploadArea.style.display = 'block';
  imagePreview.style.display = 'none';
  hideResults();
  hideLoading();
}

// Handle predict all models
async function handlePredictAll() {
  if (!selectedFile) {
    showError('Vui lòng chọn ảnh');
    return;
  }

  // Show loading state
  showLoading();
  hideResults();
  hideError();

  try {
    // Create FormData
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('test_mode', 'true'); // Đánh dấu đây là chế độ test

    // Send request to predict_all endpoint
    const response = await fetch('/api/predict_all', {
      method: 'POST',
      body: formData,
    });

    const data = await response.json();

    if (data.success) {
      displayAllResults(data);
    } else {
      showError(data.error || 'Có lỗi xảy ra khi dự đoán');
    }
  } catch (error) {
    console.error('Error predicting:', error);
    showError('Lỗi kết nối server. Vui lòng thử lại.');
  } finally {
    hideLoading();
  }
}

// Format model name for display
function formatModelName(modelName) {
  let displayName = modelName;
  if (modelName.includes('mobilenet')) {
    displayName = displayName.replace(
      'best_mobilenetv2_strong_',
      'MobileNetV2 '
    );
    displayName = displayName.replace('best_mobilenetv2', 'MobileNetV2');
    displayName = displayName.replace(
      'ens_combo_mobilenetv2',
      'Ensemble MobileNetV2'
    );
  } else if (modelName.includes('cnn')) {
    displayName = displayName.replace('best_cnn_', 'CNN ');
    displayName = displayName.replace('best_cnnemotionnet', 'CNN EmotionNet');
    displayName = displayName.replace('ens_combo_cnn', 'Ensemble CNN');
  } else if (modelName.includes('ens_combo')) {
    displayName = displayName.replace('ens_combo_', 'Ensemble ');
  }
  displayName = displayName.replace('pipe2', 'Pipe2');
  displayName = displayName.replace('pipe3', 'Pipe3');
  displayName = displayName.replace('pipe2light', 'Pipe2Light');
  displayName = displayName.replace('_e45', ' E45');
  displayName = displayName.replace('_p1_12_p2_38', ' P1:12 P2:38');
  displayName = displayName.replace(/_/g, ' ');
  return displayName;
}

// Display all results grouped by emotion (with best model comparison)
function displayAllResults(data) {
  const allResults = data.all_results;
  const comparison = data.comparison;

  // Display best model
  if (comparison && comparison.best_model) {
    const best = comparison.best_model;
    bestModelName.textContent = formatModelName(best.model_name);
    bestEmotion.textContent = best.emotion;
    bestConfidence.textContent = `${best.confidence_percent}%`;
    bestConfidenceStat.textContent = `${best.confidence_percent}%`;
    bestScoreStat.textContent = best.composite_score.toFixed(4);
    bestAgreementStat.textContent = `${best.agreement}/${data.total_models} models`;
  }

  // Định nghĩa thứ tự hiển thị models (3 hàng x 3 cột)
  // Hàng 1: best_cnn_pipe3, best_efficientnet_b0_tl, best_mobilenetv2_tl
  // Hàng 2: best_mobilenetv2_strong_pipe2, best_mobilenetv2_strong_pipe3, ens_combo_cnn_pipe3_e45
  // Hàng 3: ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38
  const displayOrder = [
    'best_cnn_pipe3',
    'best_efficientnet_b0_tl',
    'best_mobilenetv2_tl',
    'best_mobilenetv2_strong_pipe2',
    'best_mobilenetv2_strong_pipe3',
    'ens_combo_cnn_pipe3_e45',
    'ens_combo_mobilenetv2_tl_pipe2light_p1_12_p2_38',
  ];

  // Tạo map từ model_name -> result để dễ truy cập
  const resultsMap = {};
  allResults.forEach((result) => {
    resultsMap[result.model_name] = result;
  });

  // Display all models results
  modelsGrid.innerHTML = '';

  displayOrder.forEach((modelName) => {
    const result = resultsMap[modelName];
    if (!result) return; // Bỏ qua nếu model không có trong kết quả

    const isBest =
      comparison &&
      comparison.best_model &&
      result.model_name === comparison.best_model.model_name;

    const modelCard = document.createElement('div');
    modelCard.className = `model-card ${isBest ? 'best' : ''}`;

    // Tìm cảm xúc có xác suất cao nhất
    const allProbs = result.all_probabilities;
    let topEmotion = result.emotion;
    let topConfidence = result.confidence_percent;

    // Kiểm tra xem có pipeline_steps không (chỉ cho best_cnn_pipe3)
    const hasPipelineSteps =
      result.pipeline_steps && Object.keys(result.pipeline_steps).length > 0;

    modelCard.innerHTML = `
      <div class="model-card-header">
        <div class="model-card-title">
          <span class="model-name">${formatModelName(result.model_name)}</span>
          ${isBest ? '<span class="best-badge">🏆 Tốt nhất</span>' : ''}
        </div>
        <div class="model-card-arch">${result.arch || ''}</div>
      </div>
      <div class="model-card-result">
        <div class="model-emotion">${
          topEmotion.charAt(0).toUpperCase() + topEmotion.slice(1)
        }</div>
        <div class="model-confidence">${topConfidence}%</div>
      </div>
      ${
        hasPipelineSteps
          ? `
      <div class="pipeline-steps-section">
        <h3 class="pipeline-steps-title">Các bước xử lý pipeline:</h3>
        <div class="pipeline-steps-grid">
          ${(function () {
              // Định nghĩa thứ tự các bước cho từng loại pipeline
              const stepOrders = {
                // Pipeline pipe2 (frequency)
                pipe2: [
                  'crop_resize',
                  'log_transform',
                  'highfreq_filter',
                  'ifft',
                  'normalize',
                ],
                // Pipeline best_cnn_pipe3 (spatial)
                best_cnn_pipe3: [
                  'median',
                  'gamma',
                  'clahe',
                  'gaussian',
                  'sharpen',
                ],
                // Pipeline efficientnet
                efficientnet: ['crop', 'resize'],
                // Pipeline mobilenet_tl
                mobilenet_tl: ['crop', 'resize', 'equalizeHist'],
              };

              // Xác định loại pipeline dựa trên các bước có sẵn
              let stepOrder = [];
              const stepKeys = Object.keys(result.pipeline_steps);

              // Kiểm tra pipeline pipe2
              if (
                stepKeys.includes('crop_resize') &&
                stepKeys.includes('log_transform')
              ) {
                stepOrder = stepOrders.pipe2;
              }
              // Kiểm tra pipeline best_cnn_pipe3
              else if (
                stepKeys.includes('median') &&
                stepKeys.includes('gamma')
              ) {
                stepOrder = stepOrders.best_cnn_pipe3;
              }
              // Kiểm tra pipeline mobilenet_tl
              else if (
                stepKeys.includes('crop') &&
                stepKeys.includes('resize') &&
                stepKeys.includes('equalizeHist')
              ) {
                stepOrder = stepOrders.mobilenet_tl;
              }
              // Kiểm tra pipeline efficientnet
              else if (stepKeys.includes('crop') && stepKeys.includes('resize')) {
                stepOrder = stepOrders.efficientnet;
              }

            // Sắp xếp các bước theo thứ tự định nghĩa
            const sortedSteps = stepOrder
              .filter((stepName) =>
                result.pipeline_steps.hasOwnProperty(stepName)
              )
              .map((stepName) => [stepName, result.pipeline_steps[stepName]]);
            // Thêm các bước khác không có trong danh sách (nếu có)
            Object.entries(result.pipeline_steps).forEach(
              ([stepName, stepImage]) => {
                if (!stepOrder.includes(stepName)) {
                  sortedSteps.push([stepName, stepImage]);
                }
              }
            );
            return sortedSteps
              .map(
                ([stepName, stepImage]) => `
              <div class="pipeline-step-item">
                <div class="pipeline-step-label">${
                  stepName.charAt(0).toUpperCase() +
                  stepName.slice(1).replace(/_/g, ' ')
                }</div>
                <img src="${stepImage}" alt="${stepName}" class="pipeline-step-image" />
              </div>
            `
              )
              .join('');
          })()}
        </div>
      </div>
      `
          : ''
      }
      <div class="model-card-probs">
        ${Object.entries(allProbs)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 3)
          .map(
            ([emotion, prob]) => `
          <div class="prob-item-small">
            <span class="prob-label-small">${
              emotion.charAt(0).toUpperCase() + emotion.slice(1)
            }</span>
            <span class="prob-value-small">${(prob * 100).toFixed(1)}%</span>
          </div>
          <div class="prob-bar-small">
            <div class="prob-bar-fill-small" style="width: ${
              prob * 100
            }%"></div>
          </div>
        `
          )
          .join('')}
      </div>
    `;

    modelsGrid.appendChild(modelCard);
  });

  // Show results
  resultsSection.style.display = 'block';
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Show loading
function showLoading() {
  loadingSection.style.display = 'block';
  let progress = 0;
  const interval = setInterval(() => {
    progress += 10;
    if (progress <= 100) {
      loadingDetail.textContent = `Đang xử lý... ${progress}%`;
    } else {
      clearInterval(interval);
    }
  }, 200);
}

// Hide loading
function hideLoading() {
  loadingSection.style.display = 'none';
  loadingDetail.textContent = '';
}

// Show error
function showError(message) {
  errorMessage.textContent = message;
  errorSection.style.display = 'block';
  errorSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Hide error
function hideError() {
  errorSection.style.display = 'none';
}

// Hide results
function hideResults() {
  resultsSection.style.display = 'none';
}
