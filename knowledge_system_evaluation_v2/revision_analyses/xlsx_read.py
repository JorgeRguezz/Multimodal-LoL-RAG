"""Minimal .xlsx reader (standard library only)."""
import zipfile,re,xml.etree.ElementTree as ET
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def col(ref):
  c=re.match(r'[A-Z]+',ref).group(); n=0
  for ch in c: n=n*26+ord(ch)-64
  return n-1
def read(path):
  z=zipfile.ZipFile(path); ss=[]
  if 'xl/sharedStrings.xml' in z.namelist():
    for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS): ss.append(''.join(t.text or '' for t in si.iter('{%s}t'%NS['m'])))
  wb=ET.fromstring(z.read('xl/workbook.xml')); rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
  rm={r.get('Id'):r.get('Target') for r in rels}
  out={}
  for s in wb.find('m:sheets',NS):
    tgt=rm[s.get('{%s}id'%NS['r'])]; tgt=tgt.lstrip('/'); tgt=tgt if tgt.startswith('xl/') else 'xl/'+tgt
    rows=[]
    for r in ET.fromstring(z.read(tgt)).iter('{%s}row'%NS['m']):
      row={}
      for c in r.findall('m:c',NS):
        v=c.find('m:v',NS); t=c.get('t')
        if t=='s' and v is not None: val=ss[int(v.text)]
        elif t=='inlineStr': val=''.join(x.text or '' for x in c.iter('{%s}t'%NS['m']))
        else: val=v.text if v is not None else ''
        row[col(c.get('r'))]=val
      rows.append([row.get(i,'') for i in range(max(row)+1)] if row else [])
    out[s.get('name')]=rows
  return out
