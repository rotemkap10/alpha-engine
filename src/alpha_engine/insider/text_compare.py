"""A bounded, deterministic extractor for original SEC report sections."""
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from difflib import SequenceMatcher
from html.parser import HTMLParser
from math import sqrt
import re
import unicodedata

VERSION = "phase4e.sec-section.v2"
BLOCK = {"div","p","li","td","th","h1","h2","h3","h4","h5","h6","section","br","tr","hr"}
VOID = {"br","hr","meta","link","img","input","wbr","col","area","base","embed","source","track"}
HIDDEN = {"script","style","ix:hidden","ix:header","head","noscript"}
ITEM = re.compile(r"^item\s+([1-9]\d?[a-c]?)\b[\s.:\-–—]*(.*)$",re.I)
PART = re.compile(r"^part\s+(ii|i)\b",re.I)
WORDS = re.compile(r"[-+]?\d+(?:[.,]\d+)*(?:%)?|[^\W\d_]+(?:['’][^\W\d_]+)*",re.U)
TOPICS = {
    "demand":r"\b(?:customer demand|demand for|demand outlook)\b",
    "backlog":r"\b(?:backlog|remaining performance obligations)\b",
    "pricing_pressure":r"\b(?:pricing pressure|price competition|pricing environment|price increases|pricing power)\b",
    "capacity_expansion":r"\b(?:capacity expansion|expand(?:ing)? (?:our |production )?capacity|new manufacturing facility)\b",
    "capacity_utilization":r"\b(?:capacity utilization|utilization rates?|available capacity)\b",
    "customer_concentration":r"\b(?:customer concentration|major customers?|significant customer)\b",
    "liquidity":r"\b(?:liquidity|working capital|cash requirements)\b",
    "debt_refinancing":r"\b(?:refinancing|refinance|debt maturit(?:y|ies))\b",
    "capital_expenditure":r"\b(?:capital expenditures?|capital spending)\b",
    "management_guidance":r"\b(?:financial guidance|earnings guidance|revenue outlook|we expect (?:revenue|sales|cash flow))\b",
    "material_business_risks":r"\b(?:material adverse effect|material risks?|significant disruption)\b",
    "material_contracts":r"\b(?:material contracts?|entered into (?:a|an|the) [\w -]{0,30} agreement)\b",
    "operational_restructuring":r"\b(?:restructuring|workforce reduction|facility closure)\b",
}
TOPICS = {key:re.compile(value,re.I) for key,value in TOPICS.items()}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).replace("\u00ad","").split())


@dataclass(frozen=True)
class Block:
    text: str
    start: int
    end: int
    anchor: str | None
    navigation_link: bool
    kind: str = ""
    in_table_cell: bool = False


class FilingParser(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.line_offsets = [0]+[m.end() for m in re.finditer("\n",html)]
        self.blocks = []
        self.stack = []
        self.buffer = []
        self.start = None
        self.link = False
        self.anchor = None
        self.fields = {}
        self.feed(html)
        self.flush(len(html))

    def position(self):
        line,column = self.getpos()
        return self.line_offsets[line-1]+column

    def flush(self,end):
        if self.buffer and (value:=normalize("".join(self.buffer))):
            kinds = [tag for tag,_,_,_,_ in self.stack if tag in BLOCK and tag not in VOID]
            in_cell = any(tag in {"td","th"} for tag,_,_,_,_ in self.stack)
            self.blocks.append(Block(value,self.start,end,self.anchor,self.link,kinds[-1] if kinds else "",in_cell))
        self.buffer.clear()
        self.start,self.anchor,self.link = None,None,False

    def handle_starttag(self,tag,attributes):
        attrs = dict(attributes)
        if tag in BLOCK or tag in HIDDEN:
            self.flush(self.position())
        style = (attrs.get("style") or "").lower().replace(" ","")
        hidden = tag in HIDDEN or "display:none" in style or "visibility:hidden" in style or "hidden" in attrs
        name = (attrs.get("name") or "").lower() if tag in {"ix:nonnumeric","ix:nonfraction"} else ""
        tagged = None
        if name in {"dei:documentfiscalperiodfocus","dei:documentfiscalyearfocus","dei:documentperiodenddate",
                    "dei:documenttype","dei:entitycentralindexkey"}:
            parts = []
            self.fields.setdefault(name,[]).append(parts)
            tagged = parts
        if tag not in VOID:
            self.stack.append((tag,hidden,(attrs.get("href") or "").startswith("#"),
                               attrs.get("id") or (attrs.get("name") if tag=="a" else None),tagged))

    def handle_endtag(self,tag):
        if tag in BLOCK or tag in HIDDEN:
            self.flush(self.position())
        index = next((i for i in reversed(range(len(self.stack))) if self.stack[i][0]==tag),None)
        if index is not None:
            del self.stack[index:]

    def handle_data(self,data):
        for _,_,_,_,field in self.stack:
            if field is not None:
                field.append(data)
        if any(hidden for _,hidden,_,_,_ in self.stack):
            return
        if self.start is None and data.strip():
            self.start = self.position()
            self.anchor = next((a for _,_,_,a,_ in reversed(self.stack) if a),None)
        if self.start is not None:
            self.buffer.append(data)
            self.link |= any(link for _,_,link,_,_ in self.stack)


def heading_context(blocks):
    """Recognize short structural headings while ignoring internal-link TOCs."""
    markers = []
    part = None
    for i,b in enumerate(blocks):
        if b.navigation_link or len(b.text)>155:
            continue
        p = PART.match(b.text)
        if p and (len(b.text)<=12 or "information" in b.text.lower()):
            part = p[1].upper()
            markers.append((i,part,None,b.text))
            continue
        item = ITEM.match(b.text)
        if item and (b.kind!="li") and not re.search(r"\.{3,}\s*\d+$",b.text):
            title = item[2]
            if not title and i+1<len(blocks) and len(blocks[i+1].text)<110 and not blocks[i+1].navigation_link:
                title = blocks[i+1].text
            markers.append((i,part,item[1].lower(),title))
    return markers


def matches_title(title,section):
    canonical=normalize(title).casefold()
    if section=="risk_factors":
        return bool(re.match(r"risk factors\b",canonical))
    return bool(re.match(r"management[’']?s? discussion and analysis\b",canonical))


def extract(html, form):
    family = form.removesuffix("/A")
    if family not in {"10-K","10-Q"}:
        raise ValueError("Filing form is outside the section contract")
    parsed = FilingParser(html)
    blocks = parsed.blocks
    markers = heading_context(blocks)
    wanted = {"risk_factors":("1a","II" if family=="10-Q" else None),
              "md_and_a":("2","I") if family=="10-Q" else ("7",None)}
    result = {}
    for name,(item,part) in wanted.items():
        choices = []
        saw_heading = False
        for n,(i,p,key,title) in enumerate(markers):
            if key!=item or (part and p!=part) or not matches_title(title,name):
                continue
            saw_heading = True
            # Repeated headers inside the same section do not close its interval.
            end = next((j for j,pp,k,_ in markers[n+1:]
                        if (k is not None and (k!=key or pp!=p)) or (k is None and pp!=p)),None)
            if end is None:
                continue
            content = [b for b in blocks[i+1:end] if not (
                b.navigation_link or b.text==title or PART.fullmatch(b.text) or re.fullmatch(r"\d{1,3}",b.text)
                or (ITEM.match(b.text) and matches_title(ITEM.match(b.text)[2],name)))]
            words = sum(len(WORDS.findall(b.text)) for b in content)
            if words>=12:
                choices.append((i,end,content,words))
        if not choices:
            result[name] = {"status":"boundary_or_substance_unresolved" if saw_heading else "missing_section"}
            continue
        i,end,content,word_count = max(choices,key=lambda x:(x[3],-x[0]))
        # Separate distinct plausible bodies instead of choosing between unrelated sections.
        if any(other_end<=i or j>=end for j,other_end,_,_ in choices if j!=i):
            result[name] = {"status":"ambiguous_repeated_sections"}
            continue
        first_text = " ".join(b.text for b in content[:4])
        status = ("incorporated_or_no_material_change" if name=="risk_factors" and word_count<220 and re.search(
            r"\b(?:no material changes|refer to .*annual report|incorporated by reference)\b",first_text,re.I)
                  else "extracted")
        result[name] = {"status":status,"heading":blocks[i],"next_heading":blocks[end],
                        "blocks":content,"token_count":word_count}
    tagged = {}
    for name,occurrences in parsed.fields.items():
        values = [normalize("".join(bits)) for bits in occurrences]
        unique = {v.casefold():v for v in values if v}
        if len(unique)==1:
            tagged[name] = next(iter(unique.values()))
    return tagged,result


def valid_pair(left,right,cutoff):
    """Require same fiscal slot in consecutive yearly periods and actual observed clocks."""
    if cutoff.tzinfo is None:
        raise ValueError("An aware comparison cutoff is required")
    a,b = (datetime.fromisoformat(r["retrieved_at"]) for r in (left,right))
    dates = [date.fromisoformat(r["period_end"]) for r in (left,right)]
    return (a.tzinfo is not None and b.tzinfo is not None and max(a,b)<cutoff
            and left["cik"]==right["cik"] and left["form"]==right["form"] in {"10-K","10-Q"}
            and left["fiscal_slot"]==right["fiscal_slot"]
            and left["fiscal_slot"] in ({"FY"} if left["form"]=="10-K" else {"Q1","Q2","Q3"})
            and 350<=(dates[1]-dates[0]).days<=380)


def term_counts(blocks):
    return Counter(token.casefold() for b in blocks for token in WORDS.findall(b.text))


def compare(before,after):
    a,b = term_counts(before),term_counts(after)
    common,union = a.keys()&b.keys(),a.keys()|b.keys()
    denom = sqrt(sum(n*n for n in a.values())*sum(n*n for n in b.values()))
    delta = SequenceMatcher(a=[x.text for x in before],b=[x.text for x in after],autojunk=False).get_opcodes()
    regrouped = sum(
        kind=="replace" and WORDS.findall(" ".join(x.text for x in before[i:j]).casefold())==
        WORDS.findall(" ".join(x.text for x in after[a:b]).casefold())
        for kind,i,j,a,b in delta
    )
    return {
        "formatting_equivalent_replaced_spans":regrouped,
        "jaccard_unique_terms":len(common)/len(union) if union else None,
        "cosine_raw_term_counts":sum(a[k]*b[k] for k in common)/denom if denom else None,
        "tokens_before":sum(a.values()),"tokens_after":sum(b.values()),
        "length_change_fraction":(sum(b.values())-sum(a.values()))/sum(a.values()) if a else None,
        "material_length_change_20pct":bool(a) and abs(sum(b.values())-sum(a.values()))>=0.2*sum(a.values()),
        "added_blocks":sum(j2-j1 for kind,_,_,j1,j2 in delta if kind=="insert"),
        "removed_blocks":sum(i2-i1 for kind,i1,i2,_,_ in delta if kind=="delete"),
        "replaced_block_spans":sum(kind=="replace" for kind,*_ in delta),
        "edits":[x for x in delta if x[0]!="equal"],
    }


def passages(before,after,edits,max_per_topic=3):
    observations=[]
    emitted=Counter()
    for kind,i,j,a,b in edits:
        for side,blocks,indices in (("earlier",before,range(i,j)),("later",after,range(a,b))):
            for index in indices:
                block=blocks[index]
                for topic,pattern in TOPICS.items():
                    if emitted[topic]<max_per_topic and pattern.search(block.text):
                        observations.append({"topic":topic,"side":side,"edit":kind,"block_index":index,
                                             "characters":[block.start,block.end],"anchor":block.anchor,
                                             "assessment":"context_review_needed"})
                        emitted[topic]+=1
    return observations
