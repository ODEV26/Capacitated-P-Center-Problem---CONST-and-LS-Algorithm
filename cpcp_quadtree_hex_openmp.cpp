// cpcp_quadtree_hex_openmp.cpp
// Heurística CPCP por densidad (peso) con Quadtree + OpenMP y cobertura HEXAGONAL (flat-top).
// Genera instancia con: n, p, w, d en un solo archivo.
//
// MODIFICADO: Añade cálculo de costo y asignación de clientes al centro más cercano
// después de la selección de centros.
//

#include <bits/stdc++.h>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

struct Point { double x,y,w; };

// -------------------- Utilidades geométricas --------------------
struct Box {
    double xmin,xmax,ymin,ymax;
    double area() const { return max(0.0,(xmax-xmin))*max(0.0,(ymax-ymin)); }
};

static inline bool point_in_hex_flattop(double px, double py, double cx, double cy, double S){
    // Hex "flat-top". Condición estándar usando half-spaces.
    double dx = fabs(px - cx);
    double dy = fabs(py - cy);
    const double a = (std::sqrt(3.0)/2.0)*S; // apotema
    if (dx > S || dy > a) return false;
    return (std::sqrt(3.0)*dx + dy) <= std::sqrt(3.0)*S;
}

static inline array<pair<double,double>,6> hex_vertices_flattop(double cx, double cy, double S){
    // Vértices en orden CCW. Flat-top: ángulos 0°,60°,120°,180°,240°,300°
    array<pair<double,double>,6> v{};
    for (int k=0;k<6;k++){
        // Usamos std::acos(-1.0) que es una forma estándar de C++ para obtener PI.
        double ang = (std::acos(-1.0)/3.0)*k; // 0,60,120,...
        v[k] = { cx + S*std::cos(ang), cy + S*std::sin(ang) };
    }
    return v;
}

// Proyección de un conjunto de puntos sobre un eje (ux,uy)
static inline pair<double,double> project_minmax(const vector<pair<double,double>>& pts, double ux, double uy){
    double mn = std::numeric_limits<double>::infinity();
    double mx = -mn;
    for (auto &p: pts){
        double pr = p.first*ux + p.second*uy;
        mn = min(mn, pr); mx = max(mx, pr);
    }
    return {mn,mx};
}

// SAT: intersección hexágono (6 vértices) vs rectángulo axis-aligned (Box)
static inline bool polygon_box_intersect_SAT(const array<pair<double,double>,6>& hex,
                                             const Box& b)
{
    // Puntos del rectángulo
    vector<pair<double,double>> R = {
        {b.xmin,b.ymin},{b.xmin,b.ymax},{b.xmax,b.ymin},{b.xmax,b.ymax}
    };
    vector<pair<double,double>> H(hex.begin(), hex.end());

    auto overlap_on_axis = [&](double ux, double uy)->bool{
        auto [hmin,hmax] = project_minmax(H, ux, uy);
        auto [rmin,rmax] = project_minmax(R, ux, uy);
        return !(hmax < rmin || rmax < hmin);
    };

    // 1) Ejes del rectángulo (x,y)
    if (!overlap_on_axis(1,0)) return false;
    if (!overlap_on_axis(0,1)) return false;

    // 2) Ejes perpendiculares a cada arista del hexágono
    for (int i=0;i<6;i++){
        int j=(i+1)%6;
        double ex = H[j].first - H[i].first;
        double ey = H[j].second - H[i].second;
        // normal a la arista
        double nx = -ey, ny = ex;
        double len = hypot(nx,ny);
        if (len <= 1e-18) continue;
        nx/=len; ny/=len;
        if (!overlap_on_axis(nx,ny)) return false;
    }
    return true;
}

static inline bool box_inside_hex(const Box& b, const array<pair<double,double>,6>& hex){
    // Todos los vértices del box dentro del hex
    auto inside = [&](double x,double y){
        bool signSet=false; double sign=0;
        for (int i=0;i<6;i++){
            int j=(i+1)%6;
            double x1=hex[i].first,  y1=hex[i].second;
            double x2=hex[j].first,  y2=hex[j].second;
            double cross = (x2-x1)*(y - y1) - (y2-y1)*(x - x1);
            if (!signSet){
                sign = (cross>=0)?1:-1; signSet=true;
            } else {
                if (cross*sign < -1e-12) return false;
            }
        }
        return true;
    };
    return inside(b.xmin,b.ymin) && inside(b.xmin,b.ymax) &&
           inside(b.xmax,b.ymin) && inside(b.xmax,b.ymax);
}

// Broad-phase rápido: AABB del hex vs box
static inline Box hex_aabb(double cx,double cy,double S){
    const double a = (std::sqrt(3.0)/2.0)*S;
    return {cx - S, cx + S, cy - a, cy + a};
}

static inline bool box_intersects_hex(const Box& b, double cx, double cy, double S){
    // Rechazo rápido por AABB
    Box hb = hex_aabb(cx,cy,S);
    if (hb.xmax < b.xmin || hb.xmin > b.xmax || hb.ymax < b.ymin || hb.ymin > b.ymax)
        return false;
    // SAT exacto
    auto hv = hex_vertices_flattop(cx,cy,S);
    return polygon_box_intersect_SAT(hv, b);
}

// -------------------- Quadtree --------------------
struct Node {
    Box b{};
    Node* ch[4]{nullptr,nullptr,nullptr,nullptr};
    vector<int> idx;      // índices de puntos (si hoja)
    double sum_w = 0.0;
    bool is_leaf() const { return ch[0]==nullptr; }
};

struct QuadTree {
    const vector<Point>* P;
    Node* root = nullptr;
    int leaf_cap = 32;
    int max_depth = 32;

    QuadTree(const vector<Point>* points, int cap=32): P(points), leaf_cap(cap){
        Box bb = bounding_box();
        if (bb.xmax-bb.xmin < 1e-9){ bb.xmin-=1; bb.xmax+=1; }
        if (bb.ymax-bb.ymin < 1e-9){ bb.ymin-=1; bb.ymax+=1; }
        root = new Node(); root->b = bb;
        vector<int> ids(P->size()); iota(ids.begin(), ids.end(), 0);
        build(root, ids, 0);
        pull(root);
    }

    ~QuadTree(){ destroy(root); }

    Box bounding_box() const {
        Box b{numeric_limits<double>::infinity(), -numeric_limits<double>::infinity(),
              numeric_limits<double>::infinity(), -numeric_limits<double>::infinity()};
        for (auto &p:*P){
            b.xmin=min(b.xmin,p.x); b.xmax=max(b.xmax,p.x);
            b.ymin=min(b.ymin,p.y); b.ymax=max(b.ymax,p.y);
        }
        if (!isfinite(b.xmin)) b={0,1,0,1};
        // pequeño padding
        double px = 0.01*(b.xmax-b.xmin+1e-9), py=0.01*(b.ymax-b.ymin+1e-9);
        b.xmin-=px; b.xmax+=px; b.ymin-=py; b.ymax+=py;
        return b;
    }

    void destroy(Node* n){
        if(!n) return;
        for(auto*c:n->ch) destroy(c);
        delete n;
    }

    void split(Node* n){
        auto &b=n->b;
        double mx=0.5*(b.xmin+b.xmax), my=0.5*(b.ymin+b.ymax);
        n->ch[0]=new Node(); n->ch[0]->b={b.xmin,mx,b.ymin,my};
        n->ch[1]=new Node(); n->ch[1]->b={mx,b.xmax,b.ymin,my};
        n->ch[2]=new Node(); n->ch[2]->b={b.xmin,mx,my,b.ymax};
        n->ch[3]=new Node(); n->ch[3]->b={mx,b.xmax,my,b.ymax};
    }

    int quadrant(const Node* n, const Point& p) const {
        double mx=0.5*(n->b.xmin+n->b.xmax), my=0.5*(n->b.ymin+n->b.ymax);
        int qx=(p.x>=mx), qy=(p.y>=my);
        return (qy<<1)|qx;
    }

    void build(Node* n, vector<int>& ids, int depth){
        if ((int)ids.size()<=leaf_cap || depth>=max_depth){
            n->idx.swap(ids);
            return;
        }
        split(n);
        array<vector<int>,4> buck;
        for(int id:ids){
            int q=quadrant(n,(*P)[id]);
            buck[q].push_back(id);
        }
        ids.clear();
        ids.shrink_to_fit();
        for(int q=0;q<4;q++)
            if(!buck[q].empty())
                build(n->ch[q], buck[q], depth+1);
    }

    double pull(Node* n){
        if (!n) return 0.0;
        if (n->is_leaf()){
            double s=0;
            for(int id:n->idx) s+=(*P)[id].w;
            n->sum_w=s;
            return s;
        }
        double s=0;
        for(auto*c:n->ch) if(c) s+=pull(c);
        n->sum_w=s;
        return s;
    }

    // suma de pesos dentro de hexágono centrado en (cx,cy) con tamaño S
    double sum_in_hex(Node* n, double cx,double cy,double S) const {
        if (!n) return 0.0;
        if (!box_intersects_hex(n->b, cx,cy,S)) return 0.0;

        auto hv = hex_vertices_flattop(cx,cy,S);
        if (box_inside_hex(n->b, hv)) return n->sum_w;

        if (n->is_leaf()){
            double acc=0.0;
            for (int id:n->idx){
                const auto& p=(*P)[id];
                if (p.w<=1e-12) continue;
                if (point_in_hex_flattop(p.x,p.y,cx,cy,S)) acc += p.w;
            }
            return acc;
        }

        double acc=0.0;
        for(auto*c:n->ch) if(c) acc+=sum_in_hex(c,cx,cy,S);
        return acc;
    }

    // Resta hasta 'cap' dentro del hex. Devuelve cuánto restó.
    // *** NO SE MODIFICA ESTA FUNCIÓN ***
    // Sigue restando peso (w) del vector P, que es 'demands' en main.
    double subtract_in_hex(Node* n, double cx,double cy,double S, double cap){
        if (!n || cap<=1e-12) return 0.0;
        if (!box_intersects_hex(n->b,cx,cy,S)) return 0.0;

        auto hv = hex_vertices_flattop(cx,cy,S);

        if (box_inside_hex(n->b, hv)){
            // Nodo completo dentro del hex.
            if (n->is_leaf()){
                double need=cap, got=0.0;
                for (int id:n->idx){
                    if (need<=1e-12) break;
                    auto& p = const_cast<Point&>((*P)[id]);
                    if (p.w<=1e-12) continue;
                    if (point_in_hex_flattop(p.x,p.y,cx,cy,S)){
                        double d=min(p.w, need);
                        p.w-=d; need-=d; got+=d;
                    }
                }
                double s=0; for(int id:n->idx) s+=(*P)[id].w;
                n->sum_w=s;
                return got;
            } else {
                double need=cap, got=0.0;
                for (auto*c:n->ch) if(c){
                    if (need<=1e-12) break;
                    double g = subtract_in_hex(c,cx,cy,S,need);
                    got+=g; need-=g;
                }
                double s=0; for(auto*c:n->ch) if(c) s+=c->sum_w;
                n->sum_w=s;
                return got;
            }
        } else {
            // Intersección parcial
            if (n->is_leaf()){
                double need=cap, got=0.0;
                for (int id:n->idx){
                    if (need<=1e-12) break;
                    auto& p = const_cast<Point&>((*P)[id]);
                    if (p.w<=1e-12) continue;
                    if (point_in_hex_flattop(p.x,p.y,cx,cy,S)){
                        double d=min(p.w, need);
                        p.w-=d; need-=d; got+=d;
                    }
                }
                double s=0; for(int id:n->idx) s+=(*P)[id].w;
                n->sum_w=s;
                return got;
            } else {
                double need=cap, got=0.0;
                for (auto*c:n->ch) if(c){
                    if (need<=1e-12) break;
                    double g = subtract_in_hex(c,cx,cy,S,need);
                    got+=g; need-=g;
                }
                double s=0; for(auto*c:n->ch) if(c) s+=c->sum_w;
                n->sum_w=s;
                return got;
            }
        }
    }
};

// -------------------- IO CSV --------------------
static inline bool parse_csv_line(const string& line, vector<string>& out){
    out.clear(); string cur; bool inq=false;
    for(char ch: line){
        if (ch=='"') inq=!inq;
        else if (ch==',' && !inq) { out.push_back(cur); cur.clear(); }
        else cur.push_back(ch);
    }
    out.push_back(cur);
    return true;
}

static inline string trim(const string& s){
    size_t a=0,b=s.size();
    while(a<b && isspace((unsigned char)s[a])) ++a;
    while(b>a && isspace((unsigned char)s[b-1])) --b;
    return s.substr(a,b-a);
}

vector<Point> load_demands_csv(const string& path){
    ifstream in(path);
    if (!in){
        cerr<<"No pude abrir "<<path<<"\n";
        exit(1);
    }
    vector<Point> v; string line; vector<string> tok; bool first=true;
    while (getline(in,line)){
        if (line.empty()) continue;
        parse_csv_line(line,tok);
        if (first && tok.size()>=2 && !isdigit((unsigned char)tok[0][0])){
            first=false; continue;
        }
        first=false;
        if (tok.size()<3) continue;
        Point p{stod(trim(tok[0])), stod(trim(tok[1])), stod(trim(tok[2]))};
        v.push_back(p);
    }
    return v;
}

struct Candidate { double x,y; };

vector<Candidate> load_candidates_csv(const string& path){
    ifstream in(path);
    if (!in){
        cerr<<"No pude abrir "<<path<<"\n";
        exit(1);
    }
    vector<Candidate> v; string line; vector<string> tok; bool first=true;
    while (getline(in,line)){
        if (line.empty()) continue;
        parse_csv_line(line,tok);
        if (first && tok.size()>=1 && !isdigit((unsigned char)tok[0][0])){
            first=false; continue;
        }
        first=false;
        if (tok.size()<2) continue;
        v.push_back({stod(trim(tok[0])), stod(trim(tok[1]))});
    }
    return v;
}

// -------------------- Distancia euclidiana --------------------
static inline double dist_euclid(double x1,double y1,double x2,double y2){
    double dx=x1-x2, dy=y1-y2;
    return std::sqrt(dx*dx + dy*dy);
}

// -------------------- Heurística abrir-hasta-satisfacer (HEX) --------------------
struct OpenCenter { double x,y, served; };

int main(int argc,char** argv){
    using clock = std::chrono::steady_clock;
    auto T0 = clock::now();

    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    if (argc<4){
        cerr<<"Uso: "<<argv[0]<<" <carpeta> <S> <C> [max_centers=-1]\n";
        cerr<<"S: tamaño del hex (centro a vértice)\n";
        return 1;
    }

    string folder = argv[1];
    double S = atof(argv[2]);      // tamaño de hex
    double C = atof(argv[3]);      // capacidad por centro
    int max_centers = (argc>=5)? atoi(argv[4]) : -1;

    string f_dem  = folder + "/puntos_aleatorios.csv";
    string f_cand = folder + "/puntos_de_recoleccion.csv";

    auto demands = load_demands_csv(f_dem);
    auto cands   = load_candidates_csv(f_cand);

    if (demands.empty()){
        cerr<<"Sin demandas.\n";
        return 1;
    }
    if (cands.empty()){
        cerr<<"Sin candidatos.\n";
        return 1;
    }

    // Guardar demandas originales para el vector w
    int n_nodes = (int)demands.size();
    vector<double> original_w(n_nodes);
    for (int i=0;i<n_nodes;++i) original_w[i] = demands[i].w;

    // 'demands' se pasa a qt. Sus pesos (w) serán modificados por subtract_in_hex,
    // pero sus coordenadas (x,y) permanecerán intactas, lo cual es lo que necesitamos.
    QuadTree qt(&demands, 32);
    double totalW = qt.root->sum_w;

    cout.setf(std::ios::fixed);
    cout<<setprecision(6);
    cout<<"Demanda total (peso): "<<totalW<<"\n";
    cout<<"Candidatos: "<<cands.size()<<" | Hex S="<<S<<" | Capacidad C="<<C<<"\n";
    cout<<"n (nodos/demandas) = " << n_nodes << "\n";

    // Archivo CSV de salida para centros abiertos (opcional, lo dejamos)
    std::ofstream out_centers((folder + "/centros_abiertos.csv").c_str());
    if (!out_centers){
        cerr << "No pude abrir archivo de salida centros_abiertos.csv\n";
        return 1;
    }
    out_centers << "x,y,servido\n";

    vector<OpenCenter> opened;
    int iter=0;

    while (qt.root->sum_w > 1e-9){
        iter++;
        // 1) cobertura por HEX de cada candidato (paralelo)
        vector<double> cover(cands.size(), 0.0);

        #pragma omp parallel for schedule(static)
        for (int i=0;i<(int)cands.size();++i){
            cover[i] = qt.sum_in_hex(qt.root, cands[i].x, cands[i].y, S);
        }

        // 2) elegir el mejor
        int best=-1; double bestCover=-1.0;
        for (int i=0;i<(int)cands.size();++i){
            if (cover[i]>bestCover){
                bestCover=cover[i];
                best=i;
            }
        }

        if (best<0 || bestCover<=1e-12){
            cerr<<"No se puede cubrir más demanda con el hexágono dado (S). Remanente="
                <<qt.root->sum_w<<"\n";
            break;
        }

        // 3) asignar hasta capacidad C dentro del hex y restar del quadtree
        // La función 'subtract_in_hex' modifica 'demands[i].w' a través del puntero 'P' en 'qt'.
        double served = qt.subtract_in_hex(qt.root, cands[best].x, cands[best].y, S, C);
        opened.push_back({cands[best].x, cands[best].y, served});

        // Guardar también en CSV
        out_centers << cands[best].x << "," << cands[best].y << "," << served << "\n";

        if (max_centers>0 && (int)opened.size()>=max_centers) break;
        if (served<=1e-12){
            cerr<<"Asignación nula; revisa S/C o candidatos.\n";
            break;
        }
    }

    double servedTotal=0.0;
    for(auto& oc:opened) servedTotal += oc.served;

    int p_centers = (int)opened.size();

    cout<<"\n=== Resultado ===\n";
    cout<<"Centros abiertos (K = p) = "<<p_centers<<"\n";
    cout<<"Peso servido: "<<servedTotal<<" / "<<totalW<<" ("
        <<(100.0*servedTotal/max(1e-12,totalW))<<"%)\n";

    if (qt.root->sum_w>1e-9)
        cout<<"Demanda remanente: "<<qt.root->sum_w<<"\n";
    else
        cout<<"Toda la demanda quedó cubierta.\n";

    // ===================== CÁLCULO DE ASIGNACIÓN Y COSTO (NUEVO) =====================
    // Stringstream para guardar los resultados de asignación
    stringstream ss_results;

    if (p_centers > 0) {
        // assignment[i] = j -> cliente 'i' (0-based) se asigna a centro 'j' (0-based)
        vector<int> assignment(n_nodes); 
        // subsets[j] = {i1, i2, ...} -> centro 'j' tiene asignados clientes i1, i2...
        vector<vector<int>> subsets(p_centers);
        double total_cost = 0.0;

        // Asignar cada punto de demanda (cliente) al centro abierto MÁS CERCANO
        // Se puede paralelizar porque cada cliente 'i' es independiente.
        #pragma omp parallel for reduction(+:total_cost)
        for (int i = 0; i < n_nodes; ++i) {
            double min_dist = numeric_limits<double>::infinity();
            int best_center = -1;

            // Encontrar el centro 'j' (de los 'p_centers' abiertos) más cercano al cliente 'i'
            for (int j = 0; j < p_centers; ++j) {
                // Usamos las coordenadas originales de 'demands[i]' y las 'opened[j]'
                double d = dist_euclid(demands[i].x, demands[i].y, opened[j].x, opened[j].y);
                if (d < min_dist) {
                    min_dist = d;
                    best_center = j;
                }
            }
            
            // Guardar la asignación para el cliente 'i'
            assignment[i] = best_center;
            
            // Sumar al costo total: peso_original * distancia_mínima
            // La reducción de OMP se encarga de sumar 'total_cost' de forma segura
            total_cost += original_w[i] * min_dist;
        } // --- fin de parallel for ---

        // Construir los subconjuntos (esto es rápido, no requiere paralelismo)
        for (int i = 0; i < n_nodes; ++i) {
            if(assignment[i] >= 0) { // Asegurarse de que se asignó
                subsets[assignment[i]].push_back(i);
            }
        }

        // --- Preparar el output de resultados ---
        ss_results.setf(std::ios::fixed);
        ss_results << setprecision(6);
        ss_results << "\nCosto total de la solución (Suma de w_i * d_ij) = " << total_cost << "\n";

        // Imprimir A (Asignación) - formato 1-based como en la imagen
        ss_results << "\nA (Asignación de clientes a centros):\n";
        ss_results << "A = {\n";
        for (int i = 0; i < n_nodes; ++i) {
            // Imprime índice de cliente 1-based (i+1) y centro 1-based (assignment[i]+1)
            ss_results << "  " << (i + 1) << ": " << (assignment[i] + 1) 
                 << ",  # El cliente " << (i + 1) << " está asignado al centro " << (assignment[i] + 1) << "\n";
        }
        ss_results << "}\n";

        // Imprimir S (Subconjuntos) - formato 1-based como en la imagen
        ss_results << "\nS (Subconjuntos de clientes asignados a cada centro):\n";
        ss_results << "S = {\n";
        for (int j = 0; j < p_centers; ++j) {
            ss_results << "  " << (j + 1) << ": {"; // Centro 1-based (j+1)
            for (size_t k = 0; k < subsets[j].size(); ++k) {
                ss_results << (subsets[j][k] + 1); // cliente 1-based (índice + 1)
                if (k < subsets[j].size() - 1) {
                    ss_results << ", ";
                }
            }
            ss_results << "},  # El centro " << (j + 1) << " tiene " << subsets[j].size() << " clientes asignados\n";
        }
        ss_results << "}\n";

    } else {
        ss_results << "\nNo se abrieron centros, no se puede calcular asignación ni costo.\n";
    }

    // --- Imprimir resultados de asignación en consola ---
    cout << ss_results.str();

    // --- Guardar resultados de asignación en archivo ---
    string f_asig = folder + "/asignacion_costo.txt";
    ofstream out_asignacion(f_asig.c_str());
    if (!out_asignacion) {
        cerr << "No pude crear archivo de asignación: " << f_asig << "\n";
    } else {
        out_asignacion << ss_results.str();
        out_asignacion.close();
        cout << "\nAsignación y costo guardados en: " << f_asig << "\n";
    }
    // =================================================================================

    // ===================== ARCHIVO ÚNICO CON n, p, w, d =====================
    // Esta parte se mantiene igual
    string finst = folder + "/instancia_cpcp.txt";
    ofstream inst(finst.c_str());
    if (!inst){
        cerr << "No pude crear archivo de instancia: " << finst << "\n";
    } else {
        inst.setf(std::ios::fixed);
        inst << setprecision(6);

        // Línea 1: n p
        inst << n_nodes << " " << p_centers << "\n";

        // Línea 2: w1 w2 ... wn (demandas originales)
        for (int i=0;i<n_nodes;++i){
            inst << original_w[i];
            if (i+1<n_nodes) inst << " ";
        }
        inst << "\n";

        // Siguientes n líneas: matriz de distancias d[i][j]
        for (int i=0;i<n_nodes;++i){
            for (int j=0;j<n_nodes;++j){
                // NOTA: El archivo de instancia sigue guardando la matriz N x N
                // de distancias entre *clientes*, como estaba en el original.
                // Esto no está relacionado con la asignación a los 'p' centros.
                double dij = dist_euclid(demands[i].x, demands[i].y,
                                         demands[j].x, demands[j].y);
                inst << dij;
                if (j+1<n_nodes) inst << " ";
            }
            inst << "\n";
        }

        inst.close();
        cout << "\nArchivo de instancia generado: " << finst << "\n";
        cout << "Formato: n p | w1..wn | matriz d[i][j]\n";
    }
    // ======================================================================

    auto T1 = clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(T1 - T0).count();
    std::cout << "\n[Tiempo total] " << ms << " ms (" << (ms/1000.0) << " s)\n";

    return 0;
}