#!/usr/bin/env python3
"""Synthetic stacks for classify_cell.py's additions to classify_segments.py's rules
(encode_batch is an encode entry; under the ids getter the main thread is in F), its
verdict thresholds, multi-letter targets and the pair table. No perf.
  python3 test_classify_cell.py <package>/postprocess"""
import json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
import classify_cell as cc
ROOT = 'python3;_start;__libc_start_main;Py_BytesMain;_PyEval_EvalFrameDefault'
fails = []
def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name)
    if not ok:
        fails.append(name)
def seg(stack, cls='main'):
    return cc.assign(stack.split(';'), cls)[0]
# encode_batch entry: a pyo3 frame under it with no rule is A (classify_segments.py alone says H)
check('encode_batch entry -> A', seg(ROOT + ';<_native::PyTokenizer>::__pymethod_encode_batch__;pyo3::types::string::PyString::to_str') == 'A')
check('encode entry still A', seg(ROOT + ';<_native::PyTokenizer>::__pymethod_encode__;pyo3::instance::Py<T>::new') == 'A')
check('fanout under encode_batch -> G', seg(ROOT + ';<_native::PyTokenizer>::__pymethod_encode_batch__;fastokens::fanout::for_each') == 'G')
# ids getter: u32_list under it -> F (classify_segments.py alone: H); the getter's own frame -> F
check('u32_list under ids getter -> F', seg(ROOT + ';<_native::PyEncoding>::__pymethod_get_py_ids__;_native::u32_list') == 'F')
check('ids getter self -> F', seg(ROOT + ';<_native::PyEncoding>::__pymethod_get_py_ids__') == 'F')
check('short-name getter -> F', seg(ROOT + ';__pymethod_get_py_ids__;u32_list') == 'F')
check('list_dealloc in the interpreter stays H', seg(ROOT + ';list_dealloc;_Py_Dealloc') == 'H')
check('other getter stays H', seg(ROOT + ';<_native::PyEncoding>::__pymethod_get_attention_mask__;_native::repeat_list') == 'H')
check('worker spin -> G', seg('fastokens-3;std::sys::thread;fastokens::fanout::worker', 'worker') == 'G')
check('bin cell: Rust under main with libc root -> E',
      seg('segcells;_start;__libc_start_main;segcells::main;<fastokens::segment_cache::SegmentCache>::insert') == 'E')
check('bin cell: harness loop -> H', seg('segcells;_start;__libc_start_main;segcells::main') == 'H')
check('bin cell: truncated stack, harness frame only -> H', seg('segcells;segcells::pass_hits') == 'H')
check('bin cell: truncated stack, cache under harness -> C',
      seg('segcells;segcells::pass_hits;<fastokens::segment_cache::SegmentCache>::encode') == 'C')
# cell rules: F-main frees its lists as F, A-utf8's str.encode is A, A's inner blocks, H release
check('F-main: list_dealloc -> F', cc.assign((ROOT + ';list_dealloc;_Py_Dealloc').split(';'), 'main', 'ids')[0] == 'F')
check('other cell: list_dealloc stays H', cc.assign((ROOT + ';list_dealloc').split(';'), 'main', 'encode')[0] == 'H')
check('A-utf8: unicode_encode_utf8 -> A', cc.assign((ROOT + ';unicode_encode;unicode_encode_utf8;__memmove_aarch64').split(';'),
                                                     'main', 'utf8')[0] == 'A')
check('A-utf8: bytes free -> A', cc.assign((ROOT + ';_Py_Dealloc;bytes_dealloc;_PyObject_Free;free').split(';'), 'main', 'utf8')[0] == 'A')
check('A-utf8: loop -> H', cc.assign((ROOT + ';PyIter_Next').split(';'), 'main', 'utf8')[0] == 'H')
E = ROOT + ';<_native::PyTokenizer>::__pymethod_encode__'
def ab(stack):
    return cc.a_block(stack.split(';'))
check('A block: from_ids memset -> calloc/memset',
      ab(E + ';<_native::PyTokenizer>::single_encoding;<fastokens::Tokenizer>::truncate_and_post_process;'
             '<fastokens::post_processors::ProcessedEncoding as fastokens::post_processors::Encoding>::from_ids;__memset_generic')
      == 'calloc/memset')
check('A block: single_encoding self -> nondefault', ab(E + ';<_native::PyTokenizer>::single_encoding') == 'nondefault')
check('A block: free under single_encoding -> release', ab(E + ';<_native::PyTokenizer>::single_encoding;__rust_dealloc;free') == 'release')
check('A block: utf8 memcpy -> utf8', ab(E + ';_native::utf8;PyUnicode_AsUTF8AndSize;__memcpy_generic') == 'utf8')
check('A block: memcpy under extend_from_slice -> pipeline',
      ab(E + ';<fastokens::Tokenizer>::encode_pipeline;<alloc::vec::Vec<u32>>::extend_from_slice;__memcpy_generic') == 'pipeline')
check('A block: Py::new -> object', ab(E + ';<pyo3::instance::Py<_native::PyEncoding>>::new;PyType_GenericAlloc') == 'object')
check('H block: dealloc -> release', cc.h_block((ROOT + ';_Py_Dealloc;tp_dealloc').split(';')) == 'release')
check('H block: loop -> other', cc.h_block((ROOT + ';PyIter_Next').split(';')) == 'other')
for share, want in ((0.80, '达标'), (0.7999, '混合'), (0.60, '混合'), (0.5999, '不采信')):
    check('verdict {} -> {}'.format(share, want), cc.verdict(share) == want)
# a whole cell: folded + measure.json, target 'DE'
d = tempfile.mkdtemp()
fl = os.path.join(d, 'flame'); os.makedirs(fl)
with open(os.path.join(fl, 'cell.folded'), 'w') as f:
    f.write(ROOT + ';<_native::PyTokenizer>::__pymethod_encode__;<fastokens::Tokenizer>::scan_text_segment 60\n')
    f.write(ROOT + ';<_native::PyTokenizer>::__pymethod_encode__;<fastokens::segment_cache::SegmentCache>::insert 25\n')
    f.write(ROOT + ' 15\n')
m = dict(id='DE-miss.seg-on1', cell='DE-miss', config='seg-on1', spec=dict(target='DE', role='part', input='prod', op='encode'),
         threads=dict(pool_workers=0), window=dict(wall_ns=25e9, cpu_cores=1.0), per_token_ns=dict(process_cpu=10.0))
json.dump(m, open(os.path.join(fl, 'measure.json'), 'w'))
r = cc.one(fl)
check('DE target sums D and E: 85%', abs(r['target_share'] - 0.85) < 1e-9 and r['verdict'] == '达标')
check('H 15% with target DE raises the alarm', r['h_alarm'])
check('H share 15%', abs(r['share_all']['H'] - 0.15) < 1e-9)
check('composition.md first line is the verdict', open(os.path.join(fl, 'composition.md')).readline().startswith('**达标**'))
print('{} failures'.format(len(fails)))
sys.exit(1 if fails else 0)
