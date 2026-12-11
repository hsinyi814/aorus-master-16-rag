"""Check measured whole-device GPU usage vs a 4GiB budget, not physical 4GB-device proof."""
import argparse,json
from pathlib import Path

def check(record:dict,budget_mib=4096,reserve_mib=512):
    resource=record.get('resources',record.get('resource',{}))
    peak=resource.get('peak_whole_gpu_used_mib_sampled')
    if peak is None:raise ValueError('Missing sampled GPU-memory peak')
    return {'sampled_peak_mib':peak,'budget_mib':budget_mib,'reserve_mib':reserve_mib,'headroom_mib':budget_mib-peak,'passes_budget_with_reserve':peak+reserve_mib <=budget_mib,'actual_4gb_gpu_verified':False,'measurement_caveat':'nvidia-smi periodic whole-GPU sampling; may miss spikes; not a hard VRAM cap'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('--reserve-mib',type=int,default=512);p.add_argument('--out',type=Path,default=Path('results/4gb_budget_assessment.json'))
    a=p.parse_args();r=check(json.loads(a.report.read_text(encoding='utf8')),reserve_mib=a.reserve_mib)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))
