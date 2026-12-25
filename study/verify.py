"""交付核验。只读原数据，检查统计总数、图表可读性和文本编码。"""
import csv,json,subprocess
from pathlib import Path
from PIL import Image
from .stats import OUT,read
from .run import ROOT


def main():
    status=[]
    assert len(read('final'))==56 and len(read('trajectory'))==1400
    assert len(read('branches'))==2112 and len(read('policy'))==768
    assert len(read('swap_actions'))==96 and len(read('swap_expectation'))==288
    for key in ['formal','swap','develop','restored']:
        paths=list((ROOT/key).rglob('*.pt'))
        n={'formal':1400,'swap':96,'develop':66,'restored':120}[key]
        assert len(paths)==n and not list((ROOT/key).rglob('*.part'))
        status.append(f'{key} {n} 检查点')
    figs=sorted((OUT/'figures').glob('*.check.json'))
    assert len(figs)>=12
    for f in figs:
        name=f.name.split('.')[0]
        data=json.loads(f.read_text())
        assert not data['problems'],(name,data['problems'])
        with Image.open(f.with_name(name+'.png')) as im:
            assert min(im.info['dpi'])>=300
            im.verify()
        pdf=f.with_name(name+'.pdf')
        subprocess.run(['pdfinfo',pdf],check=True,stdout=subprocess.DEVNULL)
        full=subprocess.check_output(['pdftotext',pdf,'-'],text=True)
        assert '\ufffd' not in full and any('\u4e00'<=ch<='\u9fff' for ch in full)
        assert 'yes' in data['fonts'][0]
        status.append(f'{name} 文字检查 {data["nlabels"]} 项，PNG 与 PDF 通过')
    for f in sorted((OUT/'tables').glob('*.tex')):
        t=f.read_text()
        assert t.count('toprule')==t.count('midrule')==t.count('bottomrule')>0
        assert t.count('{')==t.count('}')
        with f.with_suffix('.csv').open() as stream:
            data=list(csv.reader(stream))
            assert all(len(r)==len(data[0]) for r in data)
        status.append(f'{f.name} 与 CSV 结构检查通过，数据行数 {len(data)-1}')
    (OUT/'verification.txt').write_text('\n'.join(status)+'\n')
    print('VERIFY_OK',len(status))


if __name__=='__main__':main()
