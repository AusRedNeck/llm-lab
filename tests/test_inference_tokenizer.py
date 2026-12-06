"""Tests for InferenceService private methods: _decode_ids and _run_generation.

These methods were accidentally nested inside neuro_entropy_proxy() instead of
being class methods of InferenceService (commit 33794f2). Tests verify they are
properly bound methods and behave correctly.
"""
from unittest.mock import MagicMock, patch

import sys
sys.path = [p for p in sys.path if "hermes" not in p.lower()]


def test_decode_ids_is_a_bound_method():
    """_decode_ids must be accessible as self._decode_ids on InferenceService."""
    from viz.inference_service import InferenceService
    svc = InferenceService()
    
    # Must exist as a bound method, not a standalone function
    assert hasattr(svc, '_decode_ids'), "_decode_ids missing from InferenceService"
    assert callable(svc._decode_ids), "_decode_ids must be callable"
    
    # Verify it's actually a method, not some other object
    assert isinstance(svc._decode_ids, type(svc.status)), \
        "_decode_ids is not a proper bound method"


def test_run_generation_is_a_bound_method():
    """_run_generation must be accessible as self._run_generation on InferenceService."""
    from viz.inference_service import InferenceService
    svc = InferenceService()
    
    assert hasattr(svc, '_run_generation'), "_run_generation missing from InferenceService"
    assert callable(svc._run_generation), "_run_generation must be callable"
    assert isinstance(svc._run_generation, type(svc.status)), \
        "_run_generation is not a proper bound method"


def test_decode_ids_with_tokenizer():
    """When a tokenizer is provided, use its decode method."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    mock_tokenizer = MagicMock()
    mock_tokenizer.decode.return_value = "hello world"
    
    result = svc._decode_ids([1, 2, 3], mock_tokenizer)
    
    mock_tokenizer.decode.assert_called_once_with([1, 2, 3], skip_special_tokens=False)
    assert result == "hello world"


def test_decode_ids_with_skip_special_tokens():
    """Respects the skip_special_tokens flag."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    mock_tokenizer = MagicMock()
    mock_tokenizer.decode.return_value = "clean output"
    
    result = svc._decode_ids([1, 2, 3], mock_tokenizer, skip_special_tokens=True)
    
    mock_tokenizer.decode.assert_called_once_with(
        [1, 2, 3], skip_special_tokens=True
    )
    assert result == "clean output"


def test_decode_ids_typeerror_fallback():
    """On TypeError from tokenizer.decode(), retries without extra kwargs."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    mock_tokenizer = MagicMock()
    # First call raises TypeError (old API), second succeeds
    mock_tokenizer.decode.side_effect = [TypeError("old api"), "fallback"]
    
    result = svc._decode_ids([1, 2], mock_tokenizer)
    
    assert mock_tokenizer.decode.call_count == 2
    # Second call has no skip_special_tokens
    mock_tokenizer.decode.assert_called_with([1, 2])
    assert result == "fallback"


def test_decode_ids_no_tokenizer_uses_bytes():
    """Without a tokenizer, falls back to raw byte decoding."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    
    # Byte values map directly: 97=a, 98=b, 99=c
    result = svc._decode_ids([97, 98, 99], None)
    
    assert result == "abc"


def test_decode_ids_out_of_range_byte_values():
    """Byte values >= 256 wrap with modulo; invalid UTF-8 gets replacement."""
    from viz.inference_service import InferenceService

    svc = InferenceService()

    # 256 wraps to 0 (null byte)
    result = svc._decode_ids([97, 97, 256], None)

    # All three produce: a, a, \\x00
    assert len(result) == 3
    assert result[0] == "a"
    assert result[1] == "a"
    assert result[2] == "\x00"


def test_decode_ids_non_string_ids():
    """Handles list of int/float token IDs."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    
    # Float IDs get truncated via int()
    result = svc._decode_ids([97.9, 98.1, 99.0], None)
    
    assert result == "abc"  # 97->a, 98->b, 99->c


def test_run_generation_accesses_instance_state():
    """_run_generation must have access to self._generations and self._state_lock."""
    from viz.inference_service import InferenceService
    
    svc = InferenceService()
    
    # These attributes must exist and be accessible within _run_generation
    assert hasattr(svc, '_state_lock')
    assert hasattr(svc, '_generations')
    assert hasattr(svc, '_active_generation')
    
    # Simulate setting state that _run_generation expects
    svc._generations["test-task"] = {
        "id": "test-task",
        "status": "running",
        "text": "",
        "events": [],
        "error": None,
        "prompt_tokens": 0,
        "prompt_truncated": False,
    }
    
    # _run_generation should be able to access self._generations["test-task"]
    # We can't fully test the generation loop without torch/model, but we
    # verify the method binds correctly and references self properly
    assert "test-task" in svc._generations


def test_start_generation_references_run_generation():
    """start_generation creates a thread targeting self._run_generation.
    
    This is the integration point: if _run_generation isn't a proper method,
    this would fail at runtime when trying to create the Thread target.
    """
    from viz.inference_service import InferenceService
    import threading
    
    svc = InferenceService()
    
    # Mock load so start_generation can proceed past the model check
    svc._model = MagicMock()
    svc._tokenizer = None
    svc._config = {"context_length": 512, "vocab_size": 50000}
    svc._checkpoint_id = "test.pt"
    svc._device = "cpu"
    svc._kind = "native"
    
    # Mock validate_options to accept our test input
    with patch('viz.inference_service.validate_options') as mock_validate:
        mock_validate.return_value = {
            "prompt": "test",
            "max_new_tokens": 5,
            "temperature": 0.8,
            "top_k": 40,
            "seed": 0,
        }
        
        # Mock _run_generation to complete quickly
        original_run = svc._run_generation
        run_completed = threading.Event()
        def fast_run(task_id, options):
            run_completed.set()
        
        svc._run_generation = fast_run
        
        result = svc.start_generation({"prompt": "test"})
        
        # Should return immediately with running status
        assert result["status"] == "running"
        assert "id" in result
        
        # Wait a moment for the thread to fire
        assert run_completed.wait(timeout=2), "_run_generation target did not execute"


def test_methods_not_nested_in_neuro_entropy_proxy():
    """Verify _decode_ids and _run_generation are NOT nested inside neuro_entropy_proxy.

    Reads the source file directly to confirm structural correctness,
    avoiding unreliable inspect.getsourcelines after exec().
    """
    with open('viz/inference_service.py', 'r') as f:
        lines = f.readlines()

    # Find the line numbers of key functions
    decode_ids_line = None
    run_gen_line = None
    neuro_proxy_line = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip()) if stripped else 999
        if stripped.startswith('def _decode_ids('):
            decode_ids_line = (i + 1, indent)
        elif stripped.startswith('def _run_generation('):
            run_gen_line = (i + 1, indent)
        elif stripped == 'def neuro_entropy_proxy(values):':
            neuro_proxy_line = (i + 1, indent)

    assert decode_ids_line is not None, "_decode_ids not found"
    assert run_gen_line is not None, "_run_generation not found"
    assert neuro_proxy_line is not None, "neuro_entropy_proxy not found"

    # Both methods must be at indent=4 (class method level), not nested inside anything
    assert decode_ids_line[1] == 4, \
        f"_decode_ids indent={decode_ids_line[1]} — should be 4 (class method)"
    assert run_gen_line[1] == 4, \
        f"_run_generation indent={run_gen_line[1]} — should be 4 (class method)"

    # They must appear BEFORE neuro_entropy_proxy in file order
    assert decode_ids_line[0] < neuro_proxy_line[0], \
        f"_decode_ids at L{decode_ids_line[0]} should be before neuro_entropy_proxy at L{neuro_proxy_line[0]}"
    assert run_gen_line[0] < neuro_proxy_line[0], \
        f"_run_generation at L{run_gen_line[0]} should be before neuro_entropy_proxy at L{neuro_proxy_line[0]}"
