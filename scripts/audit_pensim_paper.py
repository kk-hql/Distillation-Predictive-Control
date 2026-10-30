"""Record local manuscript identity and paragraph indices without publishing full text."""
from screening.pensim_validation import *
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import argparse
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--paper',type=Path,required=True);a=ap.parse_args();p=a.paper
    with ZipFile(p) as z:root=ET.fromstring(z.read('word/document.xml'))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};paragraphs=[]
    for node in root.findall('.//w:p',ns):
        s=''.join(t.text or '' for t in node.iter() if t.tag.rsplit('}',1)[-1]=='t')
        if s.strip():paragraphs.append(s)
    dump(OUT/'paper/source_inventory.json',dict(source=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,paragraphs=len(paragraphs),first_paragraphs=paragraphs[:3],fulltext_not_republished=True))
    save_csv(OUT/'paper/paragraph_index.csv',[dict(paragraph=i+1,characters=len(s),sha256_utf8=hashlib.sha256(s.encode()).hexdigest()) for i,s in enumerate(paragraphs)])
    print('Manuscript identity and paragraph hashes recorded; full text remains local')
if __name__=='__main__':main()
