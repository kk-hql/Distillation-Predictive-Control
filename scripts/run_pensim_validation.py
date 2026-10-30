import argparse
from screening.pensim_validation import *
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--variant');ap.add_argument('--max-steps',type=int,default=N);args=ap.parse_args();write_compat_source()
    variants=CONF['full_runs'] if not args.variant else [v for v in CONF['full_runs'] if v['name']==args.variant]
    for opts in variants:
        result=run_batch(args.seed,opts,args.max_steps);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
