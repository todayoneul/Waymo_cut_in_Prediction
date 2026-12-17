# 원래 전처리에 사용한 Train 40개 파일에서 장면별 SDC ID와 검토용 지도만 읽는다.
import argparse
import csv
import json
import struct
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google_crc32c
import requests
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

BASE = 'https://storage.googleapis.com/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario/training/'
GEN = json.loads(Path(__file__).with_name('train_generations.json').read_text('utf8'))
assert set(GEN) == {f'training.tfrecord-{i:05d}-of-01000' for i in range(40)}

def scenario_class(desc):
    pool = descriptor_pool.DescriptorPool()
    for f in descriptor_pb2.FileDescriptorSet.FromString(desc.read_bytes()).file:
        pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('waymo.open_dataset.Scenario'))

def crc(data):
    v = google_crc32c.value(data)
    return (((v >> 15) | (v << 17)) + 0xa282ead8) & 0xffffffff

def records(stream):
    while True:
        header = stream.read(12)
        if not header:
            break
        n, check = struct.unpack('<QI', header)
        if check != crc(header[:8]) or n > 100_000_000:
            raise ValueError('TFRecord 헤더 오류')
        payload = stream.read(n)
        if len(payload) != n or struct.unpack('<I', stream.read(4))[0] != crc(payload):
            raise ValueError('TFRecord 본문 오류')
        yield payload

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--descriptor', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/dataset'))
    parser.add_argument('--cache', type=Path, default=Path('data/audit_cache'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--local', type=Path)
    args = parser.parse_args()
    Scenario = scenario_class(args.descriptor)
    args.cache.mkdir(exist_ok=True, parents=True)
    by_file = defaultdict(set)
    review = set()
    with (args.data/'labels.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split']=='train' and r['label_source']=='human':
                review.add(r['sample_id'])
    cases = set()
    with (args.data/'samples.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split']!='train':
                continue
            by_file[r['source_file']].add(r['scenario_id'])
            if r['sample_id'] in review:
                cases.add(r['scenario_id'])
    assert set(by_file)==set(GEN) and len(review)==314
    if not args.local:
        import shutil
        gcloud = shutil.which('gcloud') or shutil.which('gcloud.cmd')
        token = subprocess.check_output([gcloud, 'auth','print-access-token'], text=True).strip()

    def extract(stream,name):
        found = {}
        for raw in records(stream):
            scene = Scenario.FromString(raw)
            sid = scene.scenario_id
            if sid not in by_file[name]:
                continue
            assert sid not in found and scene.HasField('sdc_track_index')
            found[sid] = str(scene.tracks[scene.sdc_track_index].id)
            if sid in cases:
                (args.cache/(sid+'.pb')).write_bytes(raw)
        if set(found) != by_file[name]:
            raise ValueError('장면 누락')
        dest = args.cache/(name+'.json')
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(found,sort_keys=True),encoding='utf8')
        tmp.replace(dest)
        print(name,len(found),'ok',flush=True)

    def read(name):
        if (args.cache/(name+'.json')).exists():
            return
        if args.local:
            with (args.local/name).open('rb') as stream:
                return extract(stream,name)
        for attempt in range(3):
            try:
                with requests.get(BASE+name, params={'generation':GEN[name]},
                                  headers={'Authorization':'Bearer '+token},
                                  timeout=(20,120),stream=True) as res:
                    res.raise_for_status()
                    return extract(res.raw,name)
            except Exception as exc:
                print(name, type(exc).__name__, str(exc)[:105],flush=True)
                if attempt==2 or (isinstance(exc,requests.HTTPError) and exc.response.status_code in (401,403,404)):
                    raise
                time.sleep(3)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(read,sorted(GEN)))

if __name__=='__main__':
    main()
