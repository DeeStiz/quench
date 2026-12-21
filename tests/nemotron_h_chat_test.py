"""CPU-only tokenizer and chat parity against the downloaded Nemotron pack."""
import argparse
import json
import random
import subprocess
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

ROOT = Path(__file__).resolve().parents[1]


def cli(binary, model, requests):
    p = subprocess.run([ROOT / 'build' / binary, model],
                       input=''.join(json.dumps(r) + '\n' for r in requests),
                       text=True, encoding='utf-8', capture_output=True, check=True)
    results = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(results) == len(requests), (len(results), len(requests), p.stderr)
    return results


def tokenizer(model, tok):
    texts = ['', "We'll BUILD123Numbers 20261211\t café 中文👩🏽‍💻", '[INST] <think>é</think> [/INST]',
             'a<|im_start|>b<SPECIAL_999>c', '<s></s>', 'ＡＢ①②③０００',
             'a\x00a\u00a0b\u2029c', 'foo\r\n\n// bar\t\t   ', '\u0301Éſᵃǅ漢',
             '漢A猫Z 中文API文 Ã́ABC abcD ПриветHTTP ΑθήναSQL القِطUTF8']
    rng = random.Random(713)
    alphabet = "aAbB0_ '12\t\n/$<>" + '中猫Éᵃ🦊\u0301é\u2028ǅ１２'
    texts.extend(''.join(rng.choices(alphabet, k=rng.randrange(65))) for _ in range(4000))
    for ch in ('é', '漢', 'a', 'Z', '\u0301', '🫠', '1', ' ', '\\'):
        texts.extend([ch * 256, ('a' + ch) * 65, ch * 129 + 'b'])
    # Real vocab strings exercise pre-tokenization boundaries and BPE merges
    # that are unlikely to occur in the randomized short inputs.
    vocab = json.loads((model / 'tokenizer.json').read_text())
    added = {entry['id']: entry['content'].encode() for entry in vocab['added_tokens']}
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    absent = [i for i in range(256) if i not in visible]
    byte_of = dict(zip(map(chr, visible + list(range(256, 256 + len(absent)))),
                       visible + absent))
    raw = {idx: added[idx] if idx in added else bytes(byte_of[c] for c in token)
           for token, idx in vocab['model']['vocab'].items()}
    assert len(raw) == tok.get_vocab_size()
    for data in rng.sample(list(raw.values()), 8000):
        try:
            texts.append(data.decode())
        except UnicodeDecodeError:
            pass
    results = cli('tokenizer_cli', model, [{'text': text, 'special': True} for text in texts])
    mismatches = [(s, exp.ids, got) for s, exp, got in
                  zip(texts, tok.encode_batch(texts, add_special_tokens=False), results)
                  if exp.ids != got]
    assert not mismatches, (len(mismatches), mismatches[:5])
    assert cli('tokenizer_cli', model, [{'text': '[INST]<think>', 'special': False}])[0] != [3, 12]
    ids = sorted(raw)
    p = subprocess.run([ROOT / 'build/tokenizer_cli', model],
                       input=json.dumps({'decode': ids}) + '\n',
                       text=True, capture_output=True, check=True)
    assert bytes.fromhex(p.stdout) == b''.join(raw[i] for i in ids)
    print(f'Nemotron tokenizer: {len(texts)} cases match Hugging Face; {len(ids)} token byte strings checked')


def chat(model, tok):
    template = _compile_jinja_template((model / 'chat_template.jinja').read_text())
    user = {'role': 'user', 'content': '  Hello 中文  '}
    tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': '  Find <x>.  ',
              'parameters': {'type': 'object', 'properties': {
                  'query': {'type': 'string', 'description': '  Query.  ', 'enum': ['é', '<x>']},
                  'limit': {'type': 'integer', 'minimum': 1}, 'enabled': {'type': 'boolean'},
                  'nullable': {'type': ['integer', 'null']},
                  'either': {'type': ['integer', 'boolean']},
                  'either_json': {'oneOf': [{'type': 'integer'}, {'type': 'boolean'}]},
                  'optional': {'anyOf': [{'type': 'boolean'}, {'type': 'null'}]},
                  'extra': {'type': ['object', 'null'],
                    'default': {'z': True, 'a': None}}},
                  'required': ['query'], 'additionalProperties': False},
              'strict': True}}]
    arguments = {'query': 'café\nline 2', 'limit': 2, 'bool': False,
                 'extra': {'z': [True, None], 'a': '雪'}}
    assistant = {'role': 'assistant', 'content': '  Looking up.  ', 'reasoning_content': '  Reasoning\n中文  ',
                 'tool_calls': [{'function': {'name': 'lookup', 'arguments': arguments}},
                                {'name': 'lookup', 'arguments': {'query': 'second'}}]}
    tool = {'role': 'tool', 'content': 'résultat'}
    cases = [([user], None), ([{'role': 'system', 'content': 'System'}, user], None),
             ([user], tools), ([{'role': 'system', 'content': 'System'}, user, assistant, tool, tool], tools),
             ([user, assistant, tool, user], tools),
             ([user, {'role': 'assistant', 'content': '<think>old</think>  answer  '}, user], None),
             ([user, {'role': 'assistant', 'content': '  OK  ', 'reasoning_content': 'why'}], None),
             ([user, {'role': 'assistant', 'content': None}], None),
             ([tool, user], None), ([{'role': 'developer', 'content': 'rules'}, user], None)]
    requests, expected = [], []
    for messages, ts in cases:
        for thinking, truncate in ((True, True), (False, True), (True, False)):
            text = template.render(messages=messages, tools=ts, enable_thinking=thinking,
                                   truncate_history_thinking=truncate, add_generation_prompt=True)
            expected.append({'text': text, 'ids': tok.encode(text, add_special_tokens=False).ids})
            # The API accepts OpenAI's JSON-string arguments; Jinja expects objects.
            sent = json.loads(json.dumps(messages))
            for message in sent:
                for call in message.get('tool_calls', []):
                    if 'function' in call:
                        call['function']['arguments'] = json.dumps(call['function']['arguments'])
            request = dict(messages=sent, tools=ts, enable_thinking=thinking,
                           preserve_thinking=not truncate)
            requests.append(request)
    results = cli('chat_cli', model, requests)
    for i, (got, exp) in enumerate(zip(results, expected)):
        assert got == exp, (i, got.get('text', got), exp['text'])
    generated = ('  Je pense.</think>Voilà.\n<tool_call>\r\n<function=lookup>\r\n'
                 '<parameter=query>\r\n true \r\nsecond line\r\n</parameter>\r\n<parameter=limit>\n2\n</parameter>\n'
                 '<parameter=enabled>\nTrue\n</parameter>\n<parameter=nullable>\n null \n</parameter>\n'
                 '<parameter=either>\n True \n</parameter>\n<parameter=either_json>\nfalse\n</parameter>\n'
                 '<parameter=optional>\nNone\n</parameter>\n</function>\n</tool_call>\n<|im_end|>ignored')
    expected_parse = dict(reasoning='  Je pense.', content='Voilà.\n',
                          tool_calls=[dict(name='lookup', arguments=dict(query=' true \r\nsecond line', limit=2,
                              enabled=True, nullable=None, either=True, either_json=False, optional=None))])
    requests = [dict(parse=tok.encode(generated, add_special_tokens=False).ids, reasoning=True, tools=tools),
                dict(parse=tok.encode('OK</s>ignored', add_special_tokens=False).ids)]
    got = cli('chat_cli', model, requests)
    assert got == [expected_parse, dict(reasoning='', content='OK', tool_calls=[])], got
    print(f'Nemotron chat: {len(results)} rendered prompts and {len(got)} streaming parses match')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--only', choices=['tokenizer', 'chat'])
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    if args.only != 'chat':
        tokenizer(args.model, tok)
    if args.only != 'tokenizer':
        chat(args.model, tok)
