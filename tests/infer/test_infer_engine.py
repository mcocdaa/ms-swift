import queue
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.infer_engine.infer_engine import InferEngine
from swift.infer_engine.protocol import RequestConfig


class _FakeTokenizer:

    def __init__(self, vocab, *, all_special_ids=(), added_tokens_decoder=None, eos_token_id=None):
        self._vocab = vocab
        self._id_to_text = {ids[0]: text for text, ids in vocab.items() if len(ids) == 1}
        self.all_special_ids = list(all_special_ids)
        self.added_tokens_decoder = dict(added_tokens_decoder or {})
        self.eos_token_id = eos_token_id

    def encode(self, text, add_special_tokens=False):
        return list(self._vocab[text])

    def decode(self, token_ids):
        return ''.join(self._id_to_text.get(tid, f'<{tid}>') for tid in token_ids)


class _TestEngine(InferEngine):

    async def infer_async(self, infer_request, request_config, **kwargs):
        raise NotImplementedError


class _TimeoutQueue(queue.Queue):

    def get(self, block=True, timeout=None):
        return super().get(block=block, timeout=0.5)


async def _failing_stream():

    async def _generator():
        raise RuntimeError('stream failed')
        yield

    return _generator()


class TestInferEngine(unittest.TestCase):

    def setUp(self):
        self.engine = object.__new__(_TestEngine)
        self.progress = Mock()

    @patch('swift.infer_engine.infer_engine.Queue', _TimeoutQueue)
    def test_stream_error_is_raised_in_strict_mode(self):
        self.engine.strict = True
        iterator = self.engine.async_iter_to_iter(_failing_stream(), self.progress, metrics=None)

        with self.assertRaisesRegex(RuntimeError, 'stream failed'):
            next(iterator)

        self.progress.update.assert_called_once_with()

    @patch('swift.infer_engine.infer_engine.Queue', _TimeoutQueue)
    def test_stream_error_ends_iteration_in_non_strict_mode(self):
        self.engine.strict = False
        iterator = self.engine.async_iter_to_iter(_failing_stream(), self.progress, metrics=None)

        with self.assertRaises(StopIteration):
            next(iterator)

        self.progress.update.assert_called_once_with()


class TestSplitStopWords(unittest.TestCase):

    def _make_engine(self, tokenizer):
        engine = object.__new__(_TestEngine)
        engine.processor = tokenizer
        return engine

    def test_special_token_strings_route_to_token_ids_only(self):
        # Covers all_special_ids, added_tokens_decoder(special=True), and eos_token_id (int & list).
        tok = _FakeTokenizer(
            vocab={
                '<|stop_a|>': [101],
                '<|stop_b|>': [102],
                '<|stop_c|>': [103],
                '<|stop_d|>': [104],
            },
            all_special_ids=[101],
            added_tokens_decoder={102: SimpleNamespace(special=True)},
            eos_token_id=[103, 104],
        )
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words(
            ['<|stop_a|>', '<|stop_b|>', '<|stop_c|>', '<|stop_d|>'])
        self.assertEqual(stop, [])
        self.assertEqual(stop_token_ids, [101, 102, 103, 104])

        tok_int_eos = _FakeTokenizer(vocab={'<eos>': [2]}, eos_token_id=2)
        stop2, ids2 = self._make_engine(tok_int_eos)._split_stop_words(['<eos>'])
        self.assertEqual(stop2, [])
        self.assertEqual(ids2, [2])

    def test_explicit_single_token_id_routes_to_token_ids_only(self):
        tok = _FakeTokenizer(vocab={'\n': [198], '}': [92]})
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words([[198], 92])
        self.assertEqual(stop, [])
        self.assertEqual(stop_token_ids, [198, 92])

    def test_multi_token_stop_strings_stay_in_stop_only(self):
        tok = _FakeTokenizer(vocab={'\nUser:': [198, 50], '<|end|>': [27, 91, 408, 91, 29]})
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words(['\nUser:', '<|end|>'])
        self.assertEqual(stop, ['\nUser:', '<|end|>'])
        self.assertEqual(stop_token_ids, [])

    def test_non_special_single_token_strings_stay_in_both(self):
        tok = _FakeTokenizer(vocab={'\n': [198], '}': [92]})
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words(['\n', '}'])
        self.assertEqual(stop, ['\n', '}'])
        self.assertEqual(stop_token_ids, [198, 92])

    def test_multi_token_id_list_decodes_into_stop_only(self):
        tok = _FakeTokenizer(vocab={'a': [10], 'b': [20]})
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words([[10, 20]])
        self.assertEqual(stop, ['ab'])
        self.assertEqual(stop_token_ids, [])

    def test_non_special_added_token_stays_in_stop_and_token_ids(self):
        tok = _FakeTokenizer(
            vocab={'<custom>': [300]},
            added_tokens_decoder={300: SimpleNamespace(special=False)},
        )
        stop, stop_token_ids = self._make_engine(tok)._split_stop_words(['<custom>'])
        self.assertEqual(stop, ['<custom>'])
        self.assertEqual(stop_token_ids, [300])

    def test_vllm_add_stop_words_splits_combined_sources_while_legacy_helper_unchanged(self):
        tok = _FakeTokenizer(
            vocab={
                '<eos>': [2],
                '<|turn|>': [200],
                '\nUser:': [198, 50],
                '\n': [198]
            },
            all_special_ids=[2, 200],
            eos_token_id=2,
        )
        # Import VllmEngine cleanly even when optional vllm runtime is absent.
        fake_vllm = types.ModuleType('vllm')
        fake_vllm.__path__ = []
        fake_vllm.__version__ = '0.9.0'
        for attr in ('AsyncEngineArgs', 'AsyncLLMEngine', 'EngineArgs', 'LLMEngine', 'SamplingParams'):
            setattr(fake_vllm, attr, object)
        fake_pooling = types.ModuleType('vllm.pooling_params')
        fake_pooling.PoolingParams = object
        fake_sampling = types.ModuleType('vllm.sampling_params')
        fake_sampling.StructuredOutputsParams = object
        fake_lora = types.ModuleType('vllm.lora')
        fake_lora.__path__ = []
        fake_lora_req = types.ModuleType('vllm.lora.request')
        fake_lora_req.LoRARequest = object
        modules = {
            'vllm': fake_vllm,
            'vllm.pooling_params': fake_pooling,
            'vllm.sampling_params': fake_sampling,
            'vllm.lora': fake_lora,
            'vllm.lora.request': fake_lora_req,
        }
        had_vllm_engine = 'swift.infer_engine.vllm_engine' in sys.modules
        with patch.dict(sys.modules, modules):
            from swift.infer_engine.vllm_engine import VllmEngine
            vllm_engine = object.__new__(VllmEngine)
            vllm_engine.processor = tok
            vllm_engine.template = SimpleNamespace(template_meta=SimpleNamespace(stop_words=['<|turn|>', '<eos>']))
            vllm_engine.generation_config = SimpleNamespace(stop=['\nUser:'])
            params = SimpleNamespace(stop=None, stop_token_ids=None)
            vllm_engine._add_stop_words(params, RequestConfig(stop=['\n', [2]]))
            self.assertEqual(params.stop, ['\n', '\nUser:'])
            self.assertEqual(params.stop_token_ids, [198, 2, 200])
        if not had_vllm_engine:
            sys.modules['swift.infer_engine'].__dict__.pop('vllm_engine', None)

        # Legacy helper used by TransformersEngine / ollama export keeps string stops intact.
        legacy = self._make_engine(tok)._get_stop_words(['<|turn|>', '<eos>', '\n'])
        self.assertEqual(legacy, ['<|turn|>', '<eos>', '\n'])


if __name__ == '__main__':
    unittest.main()
