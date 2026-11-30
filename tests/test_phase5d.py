from datetime import date
from hashlib import sha256
from zipfile import ZipFile

from alpha_engine.features.historical_recovery import divide_long_gaps, seeded_order
from alpha_engine.features.research_universe import Cover, Interval
from alpha_engine.features.sec_cover_archive import scan_archive, share_class


def test_dimensional_class_resolves_an_unqualified_title_and_flags_conflicts():
    tags = "ClassOfStock=CommonClassB;"
    assert share_class("Common Stock", tags) == "class b"
    assert share_class("Class B Common Stock", tags) == "class b"
    assert share_class("Class A Common Stock", tags) == "other"
    assert share_class("Class B Warrants to purchase Common Stock", tags) == "other"


def test_sec_scanner_joins_only_exact_context_with_unambiguous_values(tmp_path):
    archive = tmp_path/"notes.zip"
    header = "adsh\ttag\tversion\tddate\tqtrs\tdimh\tcoreg\tcontext\tvalue\n"
    rows = []
    for context, symbols in {"a": ("A",), "b": ("B", "AMBIGUOUS"), "c": ()}.items():
        populated = [("Security12bTitle","Common Stock"),("SecurityExchangeName","NYSEAMER")]
        for tag, value in [*populated, *(("TradingSymbol",symbol) for symbol in symbols)]:
            rows.append(f"accession\t{tag}\tdei/2020\t20200630\t0\tclassA\t\t{context}\t{value}\n")
    with ZipFile(archive,"w") as z:
        z.writestr("sub.tsv","adsh\tcik\tform\tfiled\taccepted\tinstance\tnciks\n"
                            "accession\t123\t10-Q\t20200801\t2020-08-01\tfile.htm\t1\n")
        z.writestr("txt.tsv",header+"".join(rows))
        z.writestr("dim.tsv","dimhash\tsegments\tsegt\nclassA\tClassOfStock=CommonClassA;\t0\n")
    receipt={"sha256":sha256(archive.read_bytes()).hexdigest(),"bytes":archive.stat().st_size}
    report=scan_archive(archive,receipt)
    assert report["incomplete_context_groups"]==1
    assert report["ambiguous_complete_contexts"]==1
    [observation]=report["observations"]
    assert (observation["symbol"],observation["venue"],observation["class"])==("A","XASE","class a")
    assert observation["source_rows"]["TradingSymbol"][0][1]>1


def test_bookend_extension_cannot_bridge_long_historical_gaps():
    def point(day):
        return Cover(day,"T","XNYS","class a",str(day),"https://sec.gov","abc")
    a,b,c,d=map(point,(date(2019,1,1),date(2019,12,1),date(2021,5,1),date(2022,1,1)))
    span = Interval("sid",9,"T",a,d)
    result=divide_long_gaps([span],{d,c,b,a})
    assert [(s.first,s.last) for s in result]==[(a,b),(c,d)]
    assert not any(s.brackets(b.day,c.day) for s in result)


def test_cohort_order_is_deterministic_across_source_row_order():
    rows = [{"security_id":str(n),"first_session":date(2017+n%4,1,1),"exchange":"XNAS","cik":n+1}
            for n in range(60)]
    assert seeded_order(rows)==seeded_order(list(reversed(rows)))
