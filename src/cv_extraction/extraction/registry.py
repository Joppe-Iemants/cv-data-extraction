from importlib import import_module


STAGE_METHODS = {    
    "pdf_layout": {
        "handler": ".components.pdf.extract_layout:read_layout_stage",
        "input_kind": "pdf",
        "output_kind": "layout_pages",
        "settings": {}
    },
        "layout_reading_order": {
        "handler": ".components.text.reading_order:prepare_reading_order_stage",
        "input_kind": "layout_pages",
        "output_kind": "pages",
        "settings": {
            "min_gap": int
        }
    },
    "pdf_text": {
        "handler": ".components.pdf.extract_text:read_pdf_stage",
        "input_kind": "pdf",
        "output_kind": "pages",
        "settings": {
            "sort_text": bool
        }
    },
    "join_page_text": {
        "handler": ".components.text.join_pages:prepare_text_stage",
        "input_kind": "pages",
        "output_kind": "text",
        "settings": {
            "page_separator": str
        }
    },
    "llm_structuring": {
        "handler": ".components.structuring.from_text:structure_cv_text",
        "input_kind": "text",
        "output_kind": "cv",
        "settings": {
            "model": str,
            "base_url": str,
            "timeout_seconds": int,
            "options": dict,
            "keep_alive": str
        }
    },
    "render_pdf": {
        "handler": ".components.pdf.render_pages:render_pdf",
        "input_kind": "pdf",
        "output_kind": "images",
        "needs_stage_directory": True,
        "settings": {
            "dpi": int
        }
    },
    "tesseract_ocr": {
        "handler": ".components.ocr.tesseract:recognize_page_images",
        "input_kind": "images",
        "output_kind": "pages",
        "settings": {
            "language": str,
            "page_segmentation": int,
            "timeout_seconds": int
        }
    },
    "vlm_structuring": {
        "handler": ".components.structuring.from_images:structure_cv_images",
        "input_kind": "images",
        "output_kind": "cv",
        "settings": {
            "model_id": str,
            "load_in_4bit": bool,
            "max_new_tokens": int
        },
        "optional_settings": {
            "allow_cpu_offload": bool,
            "attention_implementation": str,
            "sdpa_backend": str,
            "logits_to_keep": int
        }
    }
}

def resolve_stage_handler(definition):
    """Import an extraction handler only when its stage runs."""
    module, function = definition["handler"].split(":")
    return getattr(import_module(module, package=__package__), function)
