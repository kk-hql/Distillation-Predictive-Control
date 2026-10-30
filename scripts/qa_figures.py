from pathlib import Path
from PIL import Image,ImageDraw
import json,os
ROOT=Path(__file__).resolve().parents[1];base=ROOT/os.environ.get('SCREENING_RESULTS_DIR','results/environment_screening_2026')
dirs=[base/'candidate_a_photobioreactor',base/'candidate_b_batch_positive_control/simple',base/'candidate_b_batch_positive_control/complex',base/'candidate_c_pensimpy']
out=base/'audit';checks=[]
for i,d in enumerate(dirs):
    if not (d/'figures').is_dir():continue
    ims=[]
    for p in sorted((d/'figures').glob('*.png')):
        raw=Image.open(p).convert('RGB');im=raw.copy();im.thumbnail((900,930));card=Image.new('RGB',(920,im.height+34),'white');card.paste(im,((920-im.width)//2,30));ImageDraw.Draw(card).text((10,8),p.name,fill='black');ims.append(card)
        pdf=p.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF')
        checks.append(dict(png=str(p.relative_to(ROOT)),width=raw.width,height=raw.height,pdf_bytes=pdf.stat().st_size,source_record=p.with_suffix('.sources.json').is_file()))
    assert len(ims)==(2 if d.name=='candidate_c_pensimpy' else 6)
    heights=[max(ims[j].height,ims[j+1].height) for j in range(0,len(ims),2)];sheet=Image.new('RGB',(1840,sum(heights)),'#eeeeee');y=0
    for j,h in zip(range(0,len(ims),2),heights):sheet.paste(ims[j],(0,y));sheet.paste(ims[j+1],(920,y));y+=h
    sheet.save(out/f'contact_{i}.png')
(out/'figure_file_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(f'{len(checks)} PNG/PDF pairs checked')
