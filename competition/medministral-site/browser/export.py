"""Add checkpoint 6250 to the public Ministral 3B q4f16 ONNX decoder.
Preserve upstream external initializers and inject the low rank updates as two
dense half-precision matmuls and one activation add per targeted projection.
Requires onnx, numpy and a checkout of MedMinistral-3B and the original graph.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import onnx
from onnx import helper, numpy_helper


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(source, adapter, destination):
    assert sha(source) == '9e591109067dcc9efc1b14daaa6e0e78ed917f03ff242a3a1bf4e3bc13478a56'
    cfg = json.loads((adapter / 'adapter_config.json').read_text())
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
    assert not cfg["fan_in_fan_out"] and not cfg["use_rslora"] and not cfg["use_dora"]
    weights = adapter/'adapter_model.safetensors'
    assert sha(weights) == '78b71390677143959b50b033ff58ce1c4286a6547771b91b09ce9a9730511cf6'
    data = weights.read_bytes()
    prefix = int.from_bytes(data[:8],'little') + 8
    tensors = json.loads(data[8:prefix])
    tensors.pop('__metadata__',None)
    def read(key):
        desc=tensors.pop(key)
        assert desc['dtype']=='BF16'
        start,end=desc['data_offsets']
        # Decode BF16 exactly before conversion to the WebGPU execution type.
        bits=np.frombuffer(data[prefix+start:prefix+end],dtype='<u2').astype('<u4') << 16
        return bits.view('<f4').reshape(desc['shape'])
    graph=onnx.load(source,load_external_data=False)
    nodes=[]
    changed=0
    for node in graph.graph.node:
        nodes.append(node)
        m=re.fullmatch(r'/model/layers\.(\d+)/(attn|mlp)/(\w+_proj)/MatMul_Q4',node.name)
        if not m: continue
        layer,part,proj=m.groups()
        if part=='attn': part='self_attn'
        target=f'base_model.model.model.language_model.layers.{layer}.{part}.{proj}'
        attrs={a.name:a.i for a in node.attribute}
        assert node.op_type=='MatMulNBits' and len(node.output)==1
        a,b=read(target+'.lora_A.weight'),read(target+'.lora_B.weight')
        assert a.shape==(16,attrs['K']) and b.shape==(attrs['N'],16)
        output=node.output[0]
        node.output[0]=output+'/base'
        left=node.input[0]
        for name,tensor in [('A',a.T),('B',b.T*(cfg['lora_alpha']/cfg['r']))]:
            label=output+'/adapter_'+name
            stored=tensor.astype(np.float16)
            assert np.all(np.isfinite(stored))
            graph.graph.initializer.append(numpy_helper.from_array(stored,name=label+'_w'))
            nodes.append(helper.make_node('MatMul',[left,label+'_w'],[label],name=label))
            left=label
        nodes.append(helper.make_node('Add',[node.output[0],left],[output],name=output+'/adapt'))
        changed+=1
    assert changed==26*7 and not tensors
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    graph.doc_string='Derived from mistralai/Ministral-3-3B-Instruct-2512-ONNX@70cdb6cc25c5aef29d01975fdc85a72f3f19b6a4, Apache 2.0. Modified by MedHue Labs with MedMinistral 3B checkpoint 6250 LoRA branches.'
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(graph,destination)
    print('Added',changed,'low-rank updates.',destination,sha(destination))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('adapter',type=Path)
    parser.add_argument('destination',type=Path)
    a=parser.parse_args()
    build(a.source,a.adapter,a.destination)
