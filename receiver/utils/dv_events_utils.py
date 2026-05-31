import dv_processing as dv

def np_to_eventStore(store_numpy):
    store = dv.EventStore()
    for i in store_numpy:
        store.push_back(*i)

    return store