# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Grid Detection and Correction System** (网格识别与校正系统) designed for TEM (Transmission Electron Microscopy) grid image processing and defect detection. The system provides grid correction, filtering, and intelligent defect detection capabilities with a modern GUI interface.

### Recent Improvements

- **Enhanced Large Image Support**: Fixed handling of ultra-high resolution images (up to 4+ billion pixels) with intelligent scaling
- **Adaptive Grid Detection**: Improved grid line detection with self-adaptive thresholding for varying image conditions
- **Robust Image I/O**: Enhanced Unicode path support and automatic image scaling for OpenCV compatibility
- **High-Resolution Processing**: Optimized for preserving image detail while maintaining performance

## Key Commands

### Running the Application

```bash
# GUI Application (Primary interface)
python grid_detection_system/gui_app.py

# Command Line Interface
python grid_detection_system/main.py --mode correct --input image.png --output corrected.png
python grid_detection_system/main.py --mode filter --input corrected.png --output filtered.png
python grid_detection_system/main.py --mode analyze --input image.png

# Enhanced Command Line Interface
python grid_detection_system/cmd_interface.py correct input.png -o corrected.png
python grid_detection_system/cmd_interface.py filter input.png -t 0.75 -s 9
python grid_detection_system/cmd_interface.py analyze input.png --line-width --membrane
```

### Testing and Validation

```bash
# Test individual components
python grid_detection_system/main.py --mode analyze --input test_image.png

# Validate grid correction on sample images
python grid_detection_system/core/grid_corrector.py

# Test defect detection functionality
python grid_detection_system/core/defect_detector.py

# Verify grid filtering system
python grid_detection_system/core/grid_filter.py

# Test command line interface
python grid_detection_system/cmd_interface.py --help
```

### Development Setup

```bash
# Install dependencies
pip install -r grid_detection_system/requirements.txt

# Create virtual environment (recommended)
python -m venv venv_grid_detection
source venv_grid_detection/bin/activate  # Linux/Mac
venv_grid_detection\Scripts\activate  # Windows

# Verify installation
python grid_detection_system/gui_app.py  # Should launch without import errors
```

## Architecture Overview

### Core Processing Pipeline

The system follows a **three-stage processing pipeline**:

1. **Grid Correction** (`grid_corrector.py`): Detects grid angle deviation and precisely corrects to target angle (default 45°)
2. **Grid Filtering** (`grid_filter.py`): Identifies and removes white grid lines while preserving sample information
3. **Defect Detection** (`defect_detector.py`): YOLOv8-based intelligent defect detection with grid-level statistics

### Module Structure

```
grid_detection_system/
├── core/                    # Core algorithm modules
│   ├── grid_corrector.py   # Grid correction using cross and corner detection
│   ├── grid_filter.py      # Grid filtering with membrane content analysis
│   ├── defect_detector.py  # YOLOv8-based defect detection
│   ├── grid_analyzer.py    # Grid line width analysis
│   ├── offset_tuner.py     # Precise grid boundary tuning
│   ├── membrane_extractor.py # Membrane marking extraction
│   └── model_manager.py    # AI model loading and management
├── gui/                     # PySide6 GUI interface
│   ├── main_window.py      # Main application window
│   ├── control_panels.py   # Processing control panels
│   ├── image_viewer.py     # Multi-tab image display
│   └── style_manager.py    # MOS2 v2.0 style management
├── utils/                   # Utility modules
│   ├── cv_unicode_io.py    # Unicode path image I/O
│   ├── image_helpers.py    # Image processing helpers
│   └── logger.py           # Logging system
├── config/                  # Configuration management
│   ├── app_config.py       # Application configuration
│   ├── settings.py         # System settings
│   └── params.json         # Default algorithm parameters
├── cmd_interface.py        # Enhanced command line interface
├── main.py                 # Basic command line entry point
└── gui_app.py              # GUI application entry point
```

### Key Design Patterns

1. **Modular Architecture**: Each processing stage is independent and can be used separately
2. **Worker Thread Pattern**: GUI operations use QThread for non-blocking processing
3. **Signal-Slot Communication**: PySide6 signals handle inter-component communication
4. **Unicode Path Support**: Special handling for Chinese/Unicode file paths
5. **Grid Coordinate System**: 9×9 grid with cell indexing (row, col) from (1,1) to (9,9)

## Core Algorithm Details

### Grid Correction Algorithm

The `GridCrossCorrector` class implements a sophisticated grid correction algorithm:

- **White Cross Detection**: Identifies central white cross marks using morphological operations
- **Corner Square Detection**: Finds four corner white squares for angle calculation
- **Angle Calculation**: Computes angle between cross-center and top-right corner
- **Precise Rotation**: High-quality image rotation with background color estimation
- **Grid Masking**: Applies mask to preserve only 9×9 grid and corner markers

### Grid Filtering Process

The filtering system in `grid_filter.py`:

- **Adaptive Line Detection**: Self-adaptive thresholding for robust grid line detection across varying image conditions
- **Enhanced Projection Analysis**: Advanced morphological operations and peak detection algorithms
- **Grid Cell Extraction**: Extracts 9×9 grid cells using detected boundaries
- **Membrane Content Analysis**: Analyzes cell content using BGR color space and HSV brightness
- **Selective Filtering**: Filters specified grid cells based on user input or membrane content
- **Fallback Mechanisms**: Multiple detection strategies with graceful degradation

### Defect Detection System

The `GridDefectDetector` class provides:

- **YOLOv8 Integration**: Uses pre-trained models for multi-class defect detection
- **Grid Mapping**: Maps defects to specific grid cells using boundary detection
- **Statistical Analysis**: Generates comprehensive grid-level defect statistics
- **Export Capabilities**: CSV and TXT report generation with grid coordinates

## Important Implementation Details

### Image Processing Conventions

- **Color Space**: BGR format for OpenCV operations
- **Coordinate System**: Image coordinates with (0,0) at top-left
- **Grid Boundaries**: 10 boundary lines for 9×9 grid (indices 0-9)
- **Cell Indexing**: Human-readable (row, col) format starting from (1,1)

### GUI Architecture

The GUI follows **MOS2 v2.0 design patterns**:

- **Multi-tab Display**: Separate tabs for original, corrected, filtered, and detection results
- **Unified Processing Panel**: Single panel for all processing operations
- **Progress Tracking**: Real-time progress updates during processing
- **Result Display**: Comprehensive result logging and statistics

### Error Handling

- **Unicode Path Support**: Special `cv_unicode_io.py` module handles Chinese paths with automatic scaling for large images
- **Graceful Degradation**: Algorithms work with partial grid detection using fallback strategies
- **Comprehensive Logging**: Detailed error reporting and debug information
- **Thread Safety**: Safe GUI updates via signal-slot mechanism
- **Large Image Support**: Automatic scaling for images exceeding OpenCV/PIL limits while preserving quality

### Configuration Management

- **JSON-based Configuration**: `config/params.json` for algorithm parameters
- **Runtime Parameters**: GUI allows real-time parameter adjustment
- **Default Values**: Sensible defaults for all processing parameters
- **Validation**: Input validation and error checking throughout

### Data Export Formats

- **CSV Export**: Grid-level defect statistics with coordinates and counts
- **TXT Export**: Detailed detection reports with grid-by-grid analysis
- **Image Export**: Corrected, filtered, and detection overlay images
- **Coordinate Systems**: Support for both original and corrected grid coordinates

## Development Notes

### Testing Strategy

- **Unit Tests**: Individual algorithm testing in `tests/` directory
- **Integration Tests**: GUI verification and end-to-end workflow testing
- **Performance Tests**: Memory and processing time optimization

### Code Style

- **Python 3.9+ Compatibility**: Modern Python features with backward compatibility
- **Type Hints**: Comprehensive type annotations for better code documentation
- **Docstrings**: Detailed documentation for all public functions and classes
- **Error Messages**: User-friendly error messages with Chinese translation support
- **Unicode Support**: Full support for Chinese file paths and content

### Performance Considerations

- **Memory Management**: Intelligent scaling for ultra-large images (up to 4+ billion pixels) while preserving detail
- **Threading**: Non-blocking GUI operations using QThread
- **Caching**: Model and font caching for repeated operations
- **Resolution Optimization**: Adaptive processing based on image size and available memory
- **Batch Processing**: Support for processing multiple images sequentially
- **High-Resolution Mode**: Optimized processing pipeline for maximum image clarity

## Common Workflows

### Complete Grid Processing Workflow

1. Load original grid image
2. Execute grid correction to correct angle deviation
3. Apply grid filtering to remove unwanted cells
4. Run defect detection on filtered result
5. Export reports in CSV/TXT format

### GUI Development

- Use `GridDetectionWorker` for long-running operations
- Connect signals to appropriate slots for UI updates
- Follow MOS2 v2.0 styling conventions
- Implement proper error handling and user feedback

### Algorithm Development

- Extend core classes in `core/` directory
- Use `cv_unicode_io.py` for file operations with Unicode path support
- Implement proper logging via `utils/logger.py`
- Add comprehensive error checking and validation
- Test new algorithms using the command line interface before GUI integration
- Follow the existing parameter configuration pattern in `config/params.json`

### Model Management

- Place YOLOv8 models in the `models/` directory
- Use `model_manager.py` for model loading and validation
- Configure model paths and parameters in the GUI
- Models are automatically cached for performance