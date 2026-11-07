# Files the first launcher release writes

Each file here is what release 0.3.0 writes for a later release to read: the launcher's request to a
handover, the plan a handover leaves a runtime, the pointer to an update in progress, and that update's
journal. An update can stop partway and be finished by any newer release, so every release must keep
accepting these exact shapes. Add a new file for a new shape; never edit one of these to make a test pass.

`<...>` marks a value the test fills in for its own installation. Field names and structure are the contract.
