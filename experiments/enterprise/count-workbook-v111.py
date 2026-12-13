"""Review-only XLSX export; preserve identifiers as text, no formulas or adjustment authority."""
import re,sys,json
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font
FIELDS=['warehouse','product','serial','location','review_status']
IDENT=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
def workbook(report,path):
 if not isinstance(report,dict) or report.get('fields')!=FIELDS or report.get('adjustment_allowed') is not False:raise ValueError('schema')
 rows=report.get('rows')
 if not isinstance(rows,list) or len(rows)>16000:raise ValueError('row limit')
 w=Workbook();s=w.active;s.title='Count review';s.append(FIELDS)
 for c in s[1]:c.font=Font(bold=True)
 for row in rows:
  if not isinstance(row,list) or len(row)!=5 or any(not isinstance(x,str) or not IDENT.fullmatch(x) for x in row[:4]) or row[4] not in ('counted','duplicate_review'):raise ValueError('invalid row')
  s.append(row)
  for c in s[s.max_row]:c.number_format='@'
 s.freeze_panes='A2';s.auto_filter.ref=s.dimensions
 for column,width in zip('ABCDE',(18,25,22,18,24)):s.column_dimensions[column].width=width
 w.save(path)
if __name__=='__main__':
 report=json.load(open(sys.argv[1],encoding='utf8'));workbook(report,sys.argv[2])
 w=load_workbook(sys.argv[2]);s=w.active
 assert [[c.value for c in row] for row in s.iter_rows(min_row=2)]==report['rows']
 assert all(c.data_type=='s' and c.number_format=='@' for row in s.iter_rows(min_row=2) for c in row)
 assert s.freeze_panes=='A2'
 print('XLSX round trip preserved',len(report['rows']),'rows as explicit text')
