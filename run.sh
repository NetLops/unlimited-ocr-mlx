#!/bin/bash
# Unlimited-OCR 快速启动脚本

set -e

MODEL_DIR="./model_hf"
OUTPUT_DIR="./output"
CONDA_ENV="unlimited-ocr"

# 颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 检查并激活 conda 环境
activate_env() {
    if conda info --envs 2>/dev/null | grep -q "^${CONDA_ENV} "; then
        echo -e "${GREEN}Activating conda env: ${CONDA_ENV}${NC}"
        eval "$(conda shell.bash hook)"
        conda activate "$CONDA_ENV"
    else
        echo -e "${YELLOW}Conda env '${CONDA_ENV}' not found.${NC}"
        echo "Create it with: conda env create -f environment.yml"
        echo "Or run: $0 setup"
        exit 1
    fi
}

usage() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  setup             Create conda environment"
    echo "  download          Download model from HF mirror"
    echo "  ocr <image>       Run OCR on a single image"
    echo "  pdf <file.pdf>    Run OCR on a PDF"
    echo "  convert           Convert weights to MLX format"
    echo ""
    echo "Options:"
    echo "  --model-dir DIR   Model directory (default: ./model_hf)"
    echo "  --output DIR      Output directory (default: ./output)"
    echo ""
    echo "Examples:"
    echo "  $0 setup"
    echo "  $0 download"
    echo "  $0 ocr test.png"
    echo "  $0 pdf document.pdf"
}

case "${1:-}" in
    setup)
        echo -e "${GREEN}Creating conda environment: ${CONDA_ENV}${NC}"
        conda env create -f environment.yml
        echo -e "${GREEN}Done! Activate with: conda activate ${CONDA_ENV}${NC}"
        ;;
    download)
        activate_env
        echo -e "${GREEN}Downloading Unlimited-OCR model...${NC}"
        python scripts/download_model.py --output-dir "$MODEL_DIR"
        ;;
    ocr)
        if [ -z "${2:-}" ]; then
            echo "Error: Please provide an image path"
            echo "Usage: $0 ocr <image_path>"
            exit 1
        fi
        activate_env
        echo -e "${GREEN}Running OCR on: $2${NC}"
        python run_mps.py --model-dir "$MODEL_DIR" --image "$2" --output "$OUTPUT_DIR"
        ;;
    pdf)
        if [ -z "${2:-}" ]; then
            echo "Error: Please provide a PDF path"
            echo "Usage: $0 pdf <pdf_path>"
            exit 1
        fi
        activate_env
        echo -e "${GREEN}Running OCR on PDF: $2${NC}"
        python run_mps.py --model-dir "$MODEL_DIR" --pdf "$2" --output "$OUTPUT_DIR"
        ;;
    convert)
        activate_env
        echo -e "${GREEN}Converting weights to MLX format...${NC}"
        python scripts/convert_weights.py --input-dir "$MODEL_DIR" --output-dir ./model_mlx
        ;;
    *)
        usage
        ;;
esac
