# Manufacturing Software: ERP, WMS and MES

## ERP

An enterprise resource planning (ERP) system is the business backbone of a company. It covers finance, purchasing, sales orders, inventory valuation, production planning and often HR in one shared database. In manufacturing, the ERP holds the bill of materials, routings, material requirements planning (MRP) and the master production schedule.

## WMS

A warehouse management system (WMS) runs the physical warehouse: receiving, put-away, bin locations, picking, packing, shipping and cycle counts. It tracks stock at the level of individual locations, lots and serial numbers, which is finer than the ERP's view. Barcode or RFID scanning feeds it in real time.

## MES

A manufacturing execution system (MES) manages work on the shop floor. It dispatches work orders to machines and operators, records start and stop times, scrap, downtime and quality checks, and builds the genealogy that links finished goods to the raw material lots they used. MES data is the basis for metrics such as overall equipment effectiveness (OEE).

## How they connect

The ERP plans what to make and when, the MES executes and reports actual production, and the WMS moves materials in and out of stock. Integration usually flows as: ERP releases a work order, WMS stages materials, MES records production, then completions and consumption post back to the ERP. Delays or mismatches between the three systems are a common source of inventory errors.

## Where AI agents fit

Agents can automate routine work across these systems: drafting purchase orders from MRP suggestions, answering "where is order X" by querying ERP, WMS and MES together, flagging anomalies in scrap or downtime, and summarizing shift reports. Because these systems hold critical records, agents usually need read access by default, approval steps before writes, and full audit logs of every action.
