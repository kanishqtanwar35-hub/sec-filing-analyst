# Using this in a CA firm

A guide for partners, managers and article assistants. It covers where the tool fits, how to use it on
a long financial document, and what still needs a person.

**In one line:** upload an annual report or filing, ask a question, and see the pages most likely to hold
the answer, so you spend your time reading the right page instead of looking for it.

## The problems it solves

| Pain point in the office | What the tool does about it | How far it goes |
|---|---|---|
| Hours go into paging through a 200-page report for one note or line item | Lists the pages most likely to hold the answer | You read the page; it may miss, so search the PDF if it does |
| Ctrl+F fails because the report uses other words ("purchases of property, plant and equipment" for capex) | Knows common accounting synonyms | About 40 terms, mostly US GAAP |
| Every page that discusses revenue matches, not the statement itself | Ranks the balance sheet, income and cash flow statements first | For metrics that live on those statements |
| An AI tool states a figure confidently and it is wrong | Looks for every figure on the pages retrieved and names any it cannot find | Checks the figure, not whether it belongs to that line item |
| A ratio in a draft cannot be traced to its inputs | Accepts a calculated figure only if its inputs are printed and the arithmetic is right | Written answers only |
| Unpublished accounts should not go into a public chatbot | Runs on the office computer | See [Client confidentiality](#client-confidentiality) |

### What that looks like

Asked "What was FY2018 capital expenditure?" of 3M's 160-page 10-K, the tool puts page 60, the cash flow
statement, first. Then, for two possible answers:

| Answer | Result |
|---|---|
| Capital expenditure was $1,577 million [p. 60]. | Verified: 1 figure(s) found in the cited pages. |
| Capital expenditure was $1,757 million [p. 60]. | Not verified: $1,757 million is not in the cited pages |

The second has two digits swapped, which is easy to miss when reading quickly.

## Where it fits

| Work in the firm | Example question | What you get | What you still do |
|---|---|---|---|
| **Analytical review** | "What are trade receivables?" | The balance sheet and related note pages | Compute and explain the movement |
| **Clients with a US listing or US parent** | "What was capital expenditure?" | The cash flow statement page in the 10-K or 20-F | Agree the figure to your working paper |
| **Peer comparison** | The same question asked of each competitor's report | The page in each report | Adjust for different policies and periods |
| **Reading a new client's accounts** | "What contingent liabilities are disclosed?" | Pages that mention them | Read the note in full |
| **Checking a drafted commentary** | Figures in an AI-written answer | Each figure marked as printed, calculated, or not found | Check that the figure belongs to the right line item |

## How to use it

```bash
pip install -e ".[app]"
python app/app.py
```

Open the address it prints, upload the PDF and ask a question. There are two modes:

- **Page finder (default).** No AI model and no key. It lists the most relevant pages and shows their text.
- **Written answers (optional).** A model writes the answer with page numbers, and every figure is checked
  against the pages it retrieved. With a local model ([Ollama](https://ollama.com)) the document stays on your computer:

  ```bash
  ollama pull llama3.1
  SFA_LLM_ENABLED=1 python app/app.py          # PowerShell: $env:SFA_LLM_ENABLED="1"; python app/app.py
  ```

| Status shown | What to do |
|---|---|
| **Checked** | Every figure is printed on a retrieved page or correctly calculated from printed figures. Still confirm the line item and year |
| **Treat with caution** | A figure or page reference could not be supported. The message names it. Go to the PDF |
| **No figures to check** | Nothing was verified. Read the page yourself |

## Indian annual reports

The tool was built and measured on US filings. For Indian reports it also:

- reads lakh and crore digit grouping (12,34,567), "Rs.", "₹" and "INR";
- checks figures written in lakh or crore against tables in rupees, thousands, lakhs, millions or crores;
- recognises the Statement of Profit and Loss, trade receivables, trade payables and finance costs.

These additions have unit tests, but **retrieval accuracy on Indian reports has not been measured**. Try it on
a report you already know before relying on it.

## What it does not do

- It works on one document at a time. It does not compare years or companies for you.
- It does not read scanned PDFs. The text must be selectable.
- It may miss the right page. On the US benchmark, the right page was among the first five for about three
  questions in four. If the answer is not there, search the PDF.
- It checks figures, not sentences. A real figure attached to the wrong line item passes.
- It is not audit evidence. Cite the source document in your working paper, not this tool.

## Client confidentiality

Published annual reports and filings are public. For unpublished accounts, use the page finder or a local model,
and do not point it at a hosted service without the client's agreement. Set `GRADIO_ANALYTICS_ENABLED=False` to
turn off the interface library's usage statistics. Never commit client documents to Git.
