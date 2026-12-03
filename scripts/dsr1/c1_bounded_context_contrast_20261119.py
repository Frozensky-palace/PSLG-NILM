"""New immutable run of bounded-context rules using the frozen scoring machinery."""
from pathlib import Path
import sys
import c1_resource_bridge_20261119 as B
import c1_whole_valley_contrast_20261119 as W
import c1_bounded_context_rules_20261119 as RULE
ROOT=B.ROOT;OLD_OUT=W.OUT;OLD_REG=W.REG
OUT=ROOT/'artifacts_local/c1_bounded_context_20261119'
REG=OUT/'registration.json'
DOC=ROOT/'docs/dataset_simulation/C1_BOUNDED_CONTEXT_REGISTRATION_2026-11-19.md'

def setup():
    W.OUT=OUT;W.REG=REG;W.OLD_OUT=OLD_OUT;W.OLD_REG=OLD_REG;W.DOC=DOC;W.RULE=RULE
    W.BASE.CATS=['missing_interval_candidate','boundary_alternative','internal_morphology','context_pending']

def check():
    for p,h in B.read(REG)['inputs'].items():B.safe(p);assert B.sha(p)==h,p

def freeze():
    pins=dict(B.read(OLD_REG)['inputs'])
    for p,h in B.read(OLD_OUT/'delivery.json')['files'].items():assert B.sha(p)==h;pins[p]=h
    for p in [OLD_REG,OLD_OUT/'delivery.json',DOC,Path(__file__),Path(RULE.__file__),Path(W.__file__)]:pins[B.rel(p)]=B.sha(p)
    for p,h in pins.items():assert B.sha(p)==h
    tests=RULE.selftest()
    B.write(REG,dict(created_at=B.now(),inputs=pins,parameters=RULE.PARAMETERS,synthetic_checks=tests,
      scope='same 170 complete candidates + 37 prefixes + 80 training caches,77 evaluable; known exposed assisted reference',
      policy='no original cut/proposal/annotation/resource changes; pending context remains denominator',
      denied=['training','waveform generation','raw H5','dev/test power','sealed REFIT'],
      position='same individual positions, correspondences and aggregation; required exact regression against previous positions'))
    print('FROZEN',len(pins),'pins',len(tests),'synthetic checks')

def route():setup();W.route()
def score():setup();W.score()
def compare():setup();W.compare()
def verify():setup();W.verify()

if __name__=='__main__':globals()[sys.argv[1]]()
