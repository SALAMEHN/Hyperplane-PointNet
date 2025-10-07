# PointNet-Encoder-Classifier-TPE

## Description

This Jupyter notebook (`Encoder-Classifier - TPE Hyperparameter.ipynb`) serves as a comprehensive framework for hyperparameter tuning in a vanilla PointNet-based encoder-classifier network. It is specifically designed for classifying point cloud data from the ShapeNet dataset, where data is stored in .txt format. Each .txt file represents a point cloud as an Nx4 array: the first three columns are x, y, z coordinates, and the fourth is a part label (though only the coordinates are utilized for the classification task in this setup). The notebook encompasses environment setup, data loading and preprocessing, interactive 3D point cloud visualization, dataset statistics gathering and plotting, handling class imbalances, hyperparameter optimization using the Tree-structured Parzen Estimator (TPE) algorithm from Hyperopt, model training and evaluation (with some sections truncated for customization), and advanced post-training analysis tools such as interactive dimensionality reduction visualizations (t-SNE, UMAP, Spectral Clustering) and extraction/plotting of metrics from TensorBoard event files.

Key features include:
- **Reproducibility Focus**: Sets random seeds across libraries (PyTorch, NumPy, random) and enforces deterministic behavior for consistent results on CPU or GPU.
- **Data Handling**: Loads point clouds from .txt files organized in class-specific directories.
- **Interactive Visualization**: A dropdown-based interface to select classes and view random 3D point clouds with color-coding by part IDs using Plotly.
- **Dataset Statistics**: Functions to compute and visualize per-class metrics like number of files, max/min/average/median/standard deviation of points per shape, across original, training, validation, and test splits.
- **Class Imbalance Correction**: Calculates file counts per class and derives weights for use in loss functions (e.g., weighted cross-entropy).
- **Data Interface**: A custom class (`ImprovedSpatialDataInterface`) to manage file paths, label mapping (class names to integers and vice versa), and efficient point cloud retrieval by index.
- **Hyperparameter Tuning**: Integrates Hyperopt's TPE algorithm to optimize parameters like learning rates, batch sizes, and more during model training (code in truncated sections for user extension).
- **Training and Logging**: (Truncated) Implements the PointNet encoder-classifier, training loops with validation, and logging metrics/class-specific scores to TensorBoard.
- **Post-Training Analysis**:
  - Interactive widget-based interface (`AltairVisualizer` class) for generating and plotting t-SNE, UMAP, and Spectral Clustering on saved feature embeddings (.npy files), with customizable parameters like components (2D/3D), perplexity, learning rate, etc.
  - Functions to extract and plot class-specific metrics (Precision, Recall, F1) and overall losses from TensorBoard events, with separate calls for "unprimed" and "primed" runs.
- **Utilities**: Includes fault handling for debugging, progress bars for long operations, and (commented) code for additional tasks like data splitting.

The notebook is optimized for local execution with hardcoded path placeholders for privacy/customization. It assumes the ShapeNet dataset is pre-organized into class directories with .txt files. Some sections are truncated or commented out, allowing users to extend or modify for their specific training workflows, but the core is self-contained for data exploration, tuning, and analysis in point cloud classification tasks.

## Requirements

Before running the notebook, ensure the following libraries are installed in your Python environment (use pip or conda; no installations occur within the notebook itself):

- **Core Libraries**: os, numpy (np), matplotlib.pyplot (plt), json, datetime, time, seaborn (sns), plotly.express (px), plotly.graph_objs (go), k3d, dash (Dash, dcc, html, Input, Output), pandas (pd), random, statistics, shutil, glob, faiss, pickle.
- **Scikit-learn Components**: sklearn.neighbors (NearestNeighbors), sklearn.metrics (precision_score, recall_score, f1_score, accuracy_score, classification_report, confusion_matrix), sklearn.manifold (TSNE), sklearn (general), collections (defaultdict, Counter), sklearn.cluster (SpectralClustering for visualizations).
- **PyTorch Ecosystem**: torch, torch.nn (nn), torch.optim (optim), torch.utils.data (DataLoader, Dataset, random_split), torch.nn.functional (F), torch.utils.tensorboard (SummaryWriter).
- **Tuning and Utils**: joblib, scipy.spatial.distance (euclidean), hyperopt (fmin, tpe, Trials, STATUS_OK, hp).
- **Debug and UI**: faulthandler, mpl_toolkits.mplot3d (Axes3D), tempfile (NamedTemporaryFile), progressbar, ipywidgets (widgets), IPython.display (display).
- **Advanced Viz**: altair (alt), umap (umap-learn).
- **TensorBoard Extraction**: tensorboard.backend.event_processing (event_accumulator).

The notebook prints the PyTorch version and checks for CUDA availability to set the device (GPU preferred for training). It's tested in environments like JupyterLab, where interactive widgets work best. No internet access is required after installation.

## Dataset

The notebook is built around the ShapeNet dataset in .txt format:
- **File Structure**: Each .txt file contains an Nx4 array per point cloud, where columns are x, y, z coordinates followed by a part label. For classification, only the first three columns (coordinates) are typically used, but the full data is loaded for flexibility.
- **Organization**: Data must be placed in a root directory with subdirectories for each class (e.g., `ShapeNet20/Earphone/Earphone_19.txt`). Class names become labels, mapped to integers (e.g., via a dictionary) with an inverse mapping for human-readable outputs.
- **Dataset Preparation and Splitting**:
  - **Original Dataset**: Start with the full ShapeNet data in a root directory (e.g., `ShapeNet/ShapeNet`), organized by class subdirs with all .txt files.
  - **Splitting Process**: The notebook does not automatically split the data; this must be done manually or via external scripts before running. Use standard practices like an 80/10/10 split (train/validation/test) per class to maintain balance.
    - For each class, list all .txt files in the original root.
    - Shuffle the list for randomness.
    - Calculate split sizes: e.g., train_size = int(0.8 * len(files)), val_size = int(0.1 * len(files)), test_size = len(files) - train_size - val_size.
    - Copy files to separate roots: e.g., create `ShapeNet_Train20`, `ShapeNet_Validation20`, `ShapeNet_Test20` with identical class subdir structures, and place files into the corresponding splits.
  - **Why Manual Splitting?**: Ensures control over imbalances and reproducibility. The notebook's statistics gathering function analyzes these splits separately to verify distributions (e.g., average points per shape in train vs. test).
  - **Path Placeholders**: Replace "ENTER YOUR LOCAL PATH HERE" with your actual paths for the original, train, val, and test roots in the statistics and other cells.
- **Labels**: Derived automatically from directory names during loading, with numerical mapping for model input and inverse for display (e.g., {0: 'Airplane', ...}).

Prepare splits beforehand to avoid biases, and use the stats section to inspect for consistency across sets.

## Usage

This section provides a detailed, step-by-step guide to using the notebook, assuming you're familiar with Jupyter but new to this specific framework. The goal is to make it straightforward: start with setup, explore data, analyze stats, handle imbalances, tune/train (extend truncated parts), and visualize results. Run cells sequentially to avoid errors, as some depend on prior outputs (e.g., device setup).

### Step 1: Setup and Preparation
- **Clone the Repo**: Download or git clone this repository to your local machine.
- **Open in Jupyter**: Launch Jupyter Notebook or JupyterLab (recommended for better widget support) and open `Encoder-Classifier - TPE Hyperparameter.ipynb`.
- **Update Paths**: Search for all instances of "ENTER YOUR LOCAL PATH HERE" (or similar placeholders) and replace them with your actual file system paths. Key ones include:
  - Sample .txt file path in the data loading cell (e.g., for quick inspection: `/path/to/ShapeNet20/Earphone/Earphone_19.txt`).
  - Dataset root directories in visualization and stats cells (e.g., `class_directory = "/path/to/ShapeNet20/"` for the main training data).
  - Original/train/val/test roots in the statistics gathering function (e.g., `original_root = "/path/to/ShapeNet/ShapeNet/"`, `train_root = "/path/to/ShapeNet_Train20/"`, etc.).
  - Output base directory for visualizations (e.g., `base_dir = "/path/to/Output-hyppar/"` where .npy files are saved).
  - Run directories for TensorBoard metric plotting (e.g., `run_dir = "/path/to/Output-hyppar/run_1/"` for unprimed runs).
- **Install Dependencies**: If not already done, install the required libraries (see Requirements section). For example, in your terminal: `pip install numpy matplotlib plotly dash pandas torch hyperopt scikit-learn altair umap-learn tensorboard`.
- **Dataset Splitting (If Not Done)**: As detailed in the Dataset section, manually split your ShapeNet data:
  - Navigate to your original root.
  - For each class directory, list all .txt files, shuffle them randomly, and compute split sizes based on your desired ratios (e.g., 80% train, 10% val, 10% test).
  - Create the target split directories with the same class substructure, then copy the appropriate files into each (train, val, test) using file operations like copy commands in your file explorer or a simple script.
  - This ensures per-class balance. Re-run the split if you want different ratios or to reshuffle.

### Step 2: Running the Notebook Cells
- **Cell 1: Environment Setup**: Run this first. It imports all libraries, sets environment variables for determinism (e.g., disables TensorFlow opts if unused, configures cuBLAS for GPU), seeds everything with 42 for reproducibility, enables fault handling, sets the device (prints "Using device: cuda" if GPU available), and checks PyTorch/CUDA. If issues, check your CUDA setup.
- **Data Loading (Section 2.1)**: Run the load_point_cloud function cell. It defines a function to read .txt files via np.loadtxt (space-delimited). Then loads a sample file (update path), prints the shape (e.g., (N, 4)) and first 5 rows. Use this to verify data format—expect floats for coords/labels.
- **Point Cloud Visualization (Section 2.2)**: Run this for interactive exploration. It redefines load_point_cloud (with error handling), visualize_point_cloud (Plotly 3D scatter with Viridis colors by part ID, legend, aspect ratio preserved; prints total/ per-part points). Sets up a dropdown widget for class selection from your root dir. Select a class (e.g., "Earphone"), and it loads/visualizes a random .txt file. Interact: Zoom/rotate in Plotly; great for spotting data issues like outliers.
- **Dataset Statistics (Section 2.3)**: Run the gather_statistics function and related cells. Define the func to scan roots, compute per-class stats (files, max/min/avg/median/std points). Set your four roots (original/train/val/test), call it for each, combine into a Pandas DF, print, and plot bars (e.g., avg points per class across splits using Matplotlib subplots). Use this to understand variances—e.g., if one class has fewer points, adjust sampling; or confirm splits are even.
- **Class Imbalance Handling**: (From context/truncated) Run cells to count files per class in your main root, compute weights (e.g., inverse frequency: total_samples / (num_classes * class_count)). Outputs a dict for use in torch.nn.CrossEntropyLoss(weights=class_weights). Apply this to mitigate biases in training.
- **Data Interface Initialization**: Run to create an instance of ImprovedSpatialDataInterface with your root path. It scans for class dirs, maps labels, collects all file paths with labels. Access via methods like get_point_cloud(index) for training loops.
- **Hyperparameter Tuning and Training (Truncated Sections)**: These are partially shown; extend as needed. Use Hyperopt's hp space (e.g., hp.uniform('lr', 1e-5, 1e-2)), define an objective func that trains the PointNet model (encoder + classifier) with params, evaluates on val, returns loss/accuracy. Call fmin with tpe.suggest. Training loop: Use DataLoader on your dataset, optimizer (e.g., Adam), loss with weights, log to TensorBoard (e.g., writer.add_scalar('Average Training Loss', loss, epoch)). Save features/labels as .npy for later viz.
- **Post-Training Visualizations**: 
  - Run the AltairVisualizer class cell. Update base_dir to your output path (where .npy saved), inverse_label_mapping (e.g., {0: 'Airplane', ...} for your classes). Init the class, call interactive_visualization()—gets a widget UI: Dropdown for run folders, components (2/3D), perplexity (30 default), etc. Click buttons to generate/plot t-SNE (TSNE fit_transform), UMAP (umap.UMAP), Spectral (SpectralClustering). 2D uses Altair (interactive scatter), 3D Plotly (3D scatter). Tweak params live for better clusters.
- **TensorBoard Metric Plotting**: Run the two versions (unprimed/primed; identical funcs, different example run_dirs). Update run_dir to a specific run (e.g., "/path/to/run_1/"). It searches for event files, loads via EventAccumulator, extracts scalars (e.g., 'Class 0 Validation Precision'), plots Matplotlib lines per class/metric over epochs. Prints available tags—use for debugging. Great for comparing runs (unprimed vs. primed, perhaps different configs).

### Step 3: Customization and Troubleshooting
- **Extend Truncated Code**: For full tuning/training, add your PointNet model def (e.g., T-Net, MLPs), dataset class (inherit torch.utils.data.Dataset, load/normalize points), train func with epochs/batches.
- **Common Tweaks**: Change seed if experimenting; adjust widget defaults (e.g., perplexity 5-50 for small data); add more metrics to plot_tensorboard_metrics.
- **Debugging**: If load fails, check .txt delimiters/files; for GPU issues, set device='cpu'; use faulthandler for segfaults; progressbar shows loop progress.
- **Running Multiple Times**: Clear outputs if re-running; outputs save to your base_dir (e.g., run_1/tsne_features.npy).
- **Best Practices**: Start with data vis/stats to validate dataset; use weights for imbalanced classes; monitor TensorBoard plots for overfitting; iterate TPE trials (e.g., max_evals=50).

Follow this, and you'll go from data setup to tuned model analysis seamlessly. If stuck, check console prints for clues.

## Outputs

- **Console/Prints**: Data shapes, point counts, available TensorBoard tags, stats tables.
- **Interactive Elements**: Dropdown for class vis, widgets for dim reduction (buttons generate on-the-fly).
- **Plots/Figures**: 3D point clouds (Plotly), bar charts for stats (Matplotlib subplots), metric curves (Matplotlib lines with legends), dim reduction scatters (Altair 2D interactive, Plotly 3D).
- **Files Generated**: .npy for features/labels (from training), TensorBoard event files per run.
