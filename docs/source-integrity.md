# Source-byte integrity and Git line endings

The `input_csv_sha256` values in the consolidated summary and audit are
historical SHA-256 hashes of exact working-tree bytes. They are not Git object
IDs or hashes of normalized CSV content. The VGG owner-review record also binds
its reviewed result CSV to its historical working-tree byte hash.

For the following three files, the verified historical working-tree bytes use
CRLF; their Git objects use LF. The last column is the SHA-256 of the raw Git
object contents and, equivalently, of the historical bytes after replacing
each CRLF with LF. It is a normalized-content checksum, not the original
working-tree byte hash. Both hashes were independently checked against the
current files and Git objects without changing the CSV data.

| Source CSV | Historical raw CRLF SHA-256 | Git-object / normalized LF SHA-256 |
| --- | --- | --- |
| `final_results/resnet/untargeted/results.csv` | `b5c4f3cffcee5a8368b52377fb32eff5c045f424b140960ef2a094dd7ab4f6af` | `c57c6e9f9d807b42acace2050cc0eadd225c8eafe830426ff699d4207b5b0f43` |
| `final_results/resnet/targeted/results.csv` | `bb410bf763569ccf464cec2bca09c81307a6f3e1f31d8822218d62809a5e3f64` | `22ff876dec0c52c788865c5565bc8548302abaf86296617d3100ef744839b16c` |
| `final_results/vgg/targeted/results.csv` | `d7d3b369e93f273c2f6cdba6cb3736e835a3d8aa61e24b6a7d11578eafa671a2` | `eb0d39967e69c0899461db0cbdbc7c1ec9a2b0c999d5241e955338e3466b22f4` |

These SHA-256 values describe file contents, not Git's own object identifiers.
The CRLF-to-LF byte comparison preserves the header, every field, record order,
all numeric text and the final newline; it is not a tolerance-based numerical
comparison. The existing raw hash records and figure-generation hashes are
unchanged. Normalization is documented as evidence, not used to replace or
weaken their exact-byte checks.

`.gitattributes` specifies `text eol=crlf` for the three white-box source CSVs,
so a Git checkout converts their LF objects to the historically recorded CRLF
bytes independently of `core.autocrlf`. The three transfer and placement source
CSVs and their comparison CSVs are already CRLF Git objects and use `-text` to
preserve those bytes. Other explicit attributes preserve the currently recorded
bytes of the consolidated CSVs and Figure 9 inputs. The attributes do not alter
the CSV fields or numbers.

Run `python -m pytest -p no:cacheprovider tests/test_source_integrity.py -q` to
check the source bytes, Git-object relationship, Git checkout filters under
multiple settings, historical manifests, and figure input hashes. This does not
run model inference or render figures. For all tests to pass, the local
checkpoints, dataset archive and validation summaries referenced by the figure
manifest must also be present.

Attributes apply to Git checkout, not necessarily Git archives or downloaded
source ZIPs. They do not automatically rewrite an existing working tree.
Preserve any local changes before refreshing a checkout; verify the resulting
raw SHA-256 against the historical manifest. Local validation artifacts and
checkpoints excluded from Git still have to be obtained separately. Until the
attribute changes are committed, another checkout will not receive them.
