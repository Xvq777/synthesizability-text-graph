import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import fs from 'node:fs/promises';

const root = dirname(fileURLToPath(import.meta.url));
const packages = process.argv[2];
if (!packages) throw new Error('Pass the bundled Node package directory.');
const resolve = createRequire(join(packages, 'resolve-manuscript-table.cjs'));
const {Workbook, SpreadsheetFile} = await import(pathToFileURL(resolve.resolve('@oai/artifact-tool')).href);
const workbook = Workbook.create();
const inputs = JSON.parse(await fs.readFile(join(root, 'qa/workbook_input.json'),'utf8'));
const number = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
for(const {name,rows} of inputs) {
  const tab = name.replace('Table_','').slice(0,31);
  const sheet = workbook.worksheets.add(tab);
  sheet.showGridLines = false;
  const matrix = rows.map((row,index)=>index===0 ? row :
    row.map(value=>value!==null && number.test(value) ? Number(value) : value));
  const header = sheet.getRangeByIndexes(0,0,1,matrix[0].length);
  sheet.getRangeByIndexes(0,0,matrix.length,matrix[0].length).values = matrix;
  header.format.fill = '#E5EFF5';
  header.format.font.bold = true;
  header.format.font.color = '#163548';
  sheet.freezePanes.freezeRows(1);
  for(let i=0;i<matrix[0].length;i++){
    const column=sheet.getRangeByIndexes(0,i,matrix.length,1);
    const label=matrix[0][i];
    const width=Math.max(label.length+3, ...matrix.slice(1).map(row=>typeof row[i]==='string'?row[i].length+3:12));
    column.format.columnWidth=Math.min(39,width);
    if(matrix.slice(1).some(row=>typeof row[i]==='number'&&!Number.isInteger(row[i]))){
      sheet.getRangeByIndexes(1,i,matrix.length-1,1).setNumberFormat('0.0000');
    }
  }
}
const output=await SpreadsheetFile.exportXlsx(workbook);
await output.save(join(root,'tables','Manuscript_tables.xlsx'));
