"""Render a contact sheet and verify scientific figure exports and source links."""
from screening.pensim_validation import *
from PIL import Image,ImageDraw
def main():
    images=[];checks=[]
    for p in sorted((OUT/'figures').glob('*.png')):
        im=Image.open(p).convert('RGB');original=im.size;im.thumbnail((760,850));card=Image.new('RGB',(780,im.height+30),'white');card.paste(im,((780-im.width)//2,30));ImageDraw.Draw(card).text((8,8),p.name,fill='black');images.append(card)
        pdf=p.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF');src=p.with_suffix('.sources.json');meta=json.loads(src.read_text());assert all((ROOT/x).is_file() for x in meta['paths'])
        checks.append(dict(file=str(p.relative_to(ROOT)),pixel_size=original,pdf_bytes=pdf.stat().st_size,sources_valid=True))
    assert len(images)==8
    heights=[max(images[j].height,images[j+1].height) for j in range(0,len(images),2)];sheet=Image.new('RGB',(1560,sum(heights)),'#eeeeee');y=0
    for j,h in zip(range(0,len(images),2),heights):sheet.paste(images[j],(0,y));sheet.paste(images[j+1],(780,y));y+=h
    sheet.save(OUT/'audit/figure_contact.png');dump(OUT/'audit/figure_file_checks.json',checks);print('8 PNG/PDF pairs and all source paths checked')
if __name__=='__main__':main()
