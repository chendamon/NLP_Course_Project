"""Select on validation execution, parallel accuracy and format; never on test or loss."""
import argparse,json,pathlib

def select(base,candidates):
    assert base['split']=='validation' and base['completed']
    assert isinstance(base.get('protocol_hash'),str) and base['protocol_hash']
    assert base.get('transport_error_episodes',0)==0,'Baseline transport failures must be resolved before selection'
    required=['execution_success_rate','parallel_accuracy','format_validity','retention_success_rate','ood_execution_success_rate']
    for key in required:assert isinstance(base.get(key),(int,float)),key
    results=[]
    for path,c in candidates:
        assert c['split']=='validation' and c['completed']
        assert c['datasets']==base['datasets'] and c['protocol']==base['protocol'],'Incomparable validation protocol'
        assert c.get('protocol_hash')==base['protocol_hash'],'Scorer or decoding configuration changed'
        for key in required:assert isinstance(c.get(key),(int,float)),key
        failures=[]
        if c.get('transport_error_episodes',0):failures.append('transport_errors')
        # Predeclared tolerances, not statistical significance claims.
        for key,tolerance in [('format_validity',.01),('parallel_accuracy',.02),('retention_success_rate',.02),('ood_execution_success_rate',.02)]:
            if c[key]<base[key]-tolerance:failures.append(key)
        score=.5*c['execution_success_rate']+.25*c['parallel_accuracy']+.25*c['format_validity']
        results.append({'path':str(path),'eligible':not failures,'failed_preservation_gates':failures,'score':score,'metrics':{k:c[k] for k in required}})
    eligible=[x for x in results if x['eligible']]
    return {'selection':max(eligible,key=lambda x:(x['score'],x['metrics']['execution_success_rate']))['path'] if eligible else None,'decision':'select_validation_candidate' if eligible else 'keep_base_no_candidate_passed','results':results,'loss_used':False,'test_used':False}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=pathlib.Path,required=True);ap.add_argument('--candidates',type=pathlib.Path,nargs='+',required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args()
    result=select(json.loads(a.baseline.read_text()),[(p,json.loads(p.read_text())) for p in a.candidates]);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
