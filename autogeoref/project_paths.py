"""Keep QGIS project layer/layout paths portable inside an extracted ZIP."""
from pathlib import Path
import zipfile
from xml.sax.saxutils import escape


def relativize_project(path,folder):
    path,folder=Path(path),Path(folder)
    temporary=path.with_suffix('.qgz.tmp')
    locations={str(folder.absolute()),str(folder.resolve())}
    prefixes={text.encode() for location in locations for text in (location,escape(location,{'"':'&quot;'}))}
    with zipfile.ZipFile(path) as source,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as target:
        for member in source.infolist():
            data=source.read(member.filename)
            if member.filename.endswith('.qgs'):
                for prefix in sorted(prefixes,key=len,reverse=True):data=data.replace(prefix+b'/',b'./')
            target.writestr(member,data)
    temporary.replace(path)
